
import argparse
from pathlib import Path

import esm
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = Path(__file__).parent / "baseline_mlp_best.pt"

ESM_MODEL_NAME = "esm2_t6_8M_UR50D"
EMBEDDING_DIM = 320
WINDOW_SIZE = 7
HALF_WINDOW = WINDOW_SIZE // 2

LABELS = ["H", "E", "C"]

DEVICE = torch.device("cpu")


# ==========================================
# 2. BASELINE MLP ARCHITECTURE
# ==========================================

class WindowMLP(nn.Module):
    def __init__(self, input_dim=2240, num_classes=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# ==========================================
# 3. LOAD TRAINED MLP
# ==========================================

def load_mlp():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = WindowMLP().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    print("MLP model loaded successfully.")

    return model


# ==========================================
# 4. LOAD ESM-2
# ==========================================

def load_esm():

    print("Loading ESM-2 model...")
    print("The pretrained weights may download on first run.")

    esm_model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()

    esm_model = esm_model.to(DEVICE)
    esm_model.eval()

    batch_converter = alphabet.get_batch_converter()

    print("ESM-2 loaded successfully.")

    return esm_model, batch_converter


# ==========================================
# 5. VALIDATE PROTEIN SEQUENCE
# ==========================================

def clean_sequence(sequence):

    sequence = "".join(sequence.split()).upper()

    if not sequence:
        raise ValueError("Protein sequence is empty.")

    allowed = set("ACDEFGHIKLMNPQRSTVWYXBZUO")

    invalid = set(sequence) - allowed

    if invalid:
        raise ValueError(
            f"Invalid amino acid characters: {sorted(invalid)}"
        )

    if len(sequence) > 1000:
        raise ValueError(
            "Sequence is too long (maximum 1000 residues)."
        )

    return sequence


# ==========================================
# 6. GENERATE ESM-2 EMBEDDINGS
# ==========================================

def generate_embeddings(sequence, esm_model, batch_converter):

    data = [("protein", sequence)]

    _, _, tokens = batch_converter(data)
    tokens = tokens.to(DEVICE)

    with torch.no_grad():

        results = esm_model(
            tokens,
            repr_layers=[6],
            return_contacts=False
        )

    embeddings = results["representations"][6][
        0, 1:len(sequence) + 1
    ]

    embeddings = embeddings.cpu().numpy().astype(np.float32)

    if embeddings.shape != (len(sequence), EMBEDDING_DIM):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    return embeddings


# ==========================================
# 7. CREATE WINDOW FEATURES
# ==========================================

def create_windows(embeddings):

    padded = np.pad(
        embeddings,
        (
            (HALF_WINDOW, HALF_WINDOW),
            (0, 0)
        ),
        mode="constant",
        constant_values=0
    )

    windows = []

    for i in range(len(embeddings)):

        window = padded[i:i + WINDOW_SIZE]

        windows.append(window.reshape(-1))

    return np.asarray(windows, dtype=np.float32)


# ==========================================
# 8. PREDICT SECONDARY STRUCTURE
# ==========================================

def predict(sequence, esm_model, batch_converter, mlp_model):

    sequence = clean_sequence(sequence)

    embeddings = generate_embeddings(
        sequence,
        esm_model,
        batch_converter
    )

    windows = create_windows(embeddings)

    x = torch.tensor(
        windows,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        logits = mlp_model(x)

        probabilities = torch.softmax(logits, dim=1)

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

    predictions = predictions.cpu().numpy()
    probabilities = probabilities.cpu().numpy()

    predicted_labels = [
        LABELS[index] for index in predictions
    ]

    result = pd.DataFrame({
        "Position": np.arange(1, len(sequence) + 1),
        "Amino_Acid": list(sequence),
        "Predicted_Structure": predicted_labels,
        "H_Probability": probabilities[:, 0],
        "E_Probability": probabilities[:, 1],
        "C_Probability": probabilities[:, 2]
    })

    return result


# ==========================================
# 9. READ FASTA FILE
# ==========================================

def read_fasta(fasta_path):

    from Bio import SeqIO

    fasta_path = Path(fasta_path)

    if not fasta_path.exists():
        raise FileNotFoundError(
            f"FASTA file not found: {fasta_path}"
        )

    records = list(SeqIO.parse(fasta_path, "fasta"))

    if not records:
        raise ValueError("No protein sequences found in FASTA file.")

    return records


# ==========================================
# 10. PROCESS MULTIPLE PROTEINS
# ==========================================

def predict_multiple(records, esm_model, batch_converter, mlp_model):

    all_results = []

    failed = []

    total = len(records)

    print(f"\nTotal proteins found: {total}")
    print("=" * 55)

    for index, record in enumerate(records, start=1):

        protein_id = record.id
        sequence = str(record.seq)

        print(
            f"\n[{index}/{total}] Processing: {protein_id}"
        )

        try:

            sequence = clean_sequence(sequence)

            print(f"Sequence length: {len(sequence)}")

            result = predict(
                sequence,
                esm_model,
                batch_converter,
                mlp_model
            )

            result.insert(
                0,
                "Protein_ID",
                protein_id
            )

            all_results.append(result)

            counts = result["Predicted_Structure"].value_counts()

            print("Prediction counts:")
            print(counts.to_string())

            print("Status: SUCCESS")

        except Exception as error:

            print(f"Status: FAILED - {error}")

            failed.append({
                "Protein_ID": protein_id,
                "Error": str(error)
            })

    if not all_results:
        raise RuntimeError(
            "Prediction failed for all protein sequences."
        )

    combined_results = pd.concat(
        all_results,
        ignore_index=True
    )

    return combined_results, failed


# ==========================================
# 11. MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Protein secondary structure prediction "
            "using ESM-2 and MLP"
        )
    )

    input_group = parser.add_mutually_exclusive_group(
        required=True
    )

    input_group.add_argument(
        "--seq",
        type=str,
        help="Single protein amino acid sequence"
    )

    input_group.add_argument(
        "--fasta",
        type=str,
        help="FASTA file containing one or multiple proteins"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="prediction.csv",
        help="Output CSV filename"
    )

    args = parser.parse_args()

    # Load models only once
    mlp_model = load_mlp()

    esm_model, batch_converter = load_esm()

    if args.seq:

        # Single sequence prediction
        result = predict(
            args.seq,
            esm_model,
            batch_converter,
            mlp_model
        )

        result.insert(
            0,
            "Protein_ID",
            "sequence"
        )

        failed = []

    else:

        # Multiple FASTA prediction
        records = read_fasta(args.fasta)

        result, failed = predict_multiple(
            records,
            esm_model,
            batch_converter,
            mlp_model
        )

    # Save CSV
    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        output_path,
        index=False
    )

    # Final report
    print("\n" + "=" * 55)
    print("PREDICTION COMPLETED")
    print("=" * 55)

    print("Total predicted residues:", len(result))

    print(
        "Successful proteins:",
        result["Protein_ID"].nunique()
    )

    print("Failed proteins:", len(failed))

    print("\nFirst 20 predictions:")

    print(
        result.head(20).to_string(index=False)
    )

    print("\nOverall structure counts:")

    print(
        result["Predicted_Structure"].value_counts()
    )

    print(f"\nFull result saved to: {output_path.resolve()}")

    if failed:

        print("\nFailed proteins:")

        for item in failed:
            print(item["Protein_ID"], ":", item["Error"])


if __name__ == "__main__":
    main()

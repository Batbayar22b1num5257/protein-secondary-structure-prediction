
# Уургийн хоёрдогч бүтцийг таамаглах систем

## 1. Төслийн танилцуулга

Энэхүү төслийн зорилго нь уургийн амин хүчлийн дараалал (Protein Sequence)-аас уургийн хоёрдогч бүтцийг (Secondary Structure) H, E, C гэсэн гурван ангиллаар таамаглах Machine Learning систем боловсруулах юм.

Төсөлд ESM-2 урьдчилан сургагдсан Protein Language Model ашиглан амин хүчлийн embedding үүсгэж, Window-based Multi-Layer Perceptron (MLP) загвараар residue бүрийн бүтцийг таамагласан.

### Таамаглах бүтцийн ангиллууд

| Тэмдэглэгээ | Утга                     |
| ---------------------- | ---------------------------- |
| H                      | Alpha helix                  |
| E                      | Beta strand                  |
| C                      | Coil / Бусад бүтэц |

## 2. Ашигласан технологи

- Python
- PyTorch
- ESM-2 (`esm2_t6_8M_UR50D`)
- NumPy
- Pandas
- Biopython
- Google Colab GPU
- Windows CPU
- DSSP (`mkdssp`)
- MMseqs2

## 3. Өгөгдөл цуглуулалт ба боловсруулалт

Уургийн бүтцийн мэдээллийг RCSB Protein Data Bank (PDB)-ээс цуглуулсан.

### Өгөгдөл сонгох нөхцөл

- Бүтцийн тодорхойлох арга: X-ray crystallography
- Resolution: 2.0 Å буюу түүнээс бага
- Уургийн дарааллын урт: 60–300 амин хүчил
- Сонгосон entity: 4,000
- Давхардалгүй PDB бүтэц: 3,971

### Secondary Structure Label үүсгэх

DSSP програм ашиглан residue бүрийн хоёрдогч бүтцийн label-ийг тодорхойлсон.

DSSP-ийн 8 ангиллыг 3 ангилал болгон нэгтгэсэн:

- H, G, I → H
- E, B → E
- Бусад төлөвүүд → C

Тодорхойгүй `?` label-ийг сургалтын өгөгдөлд ашиглаагүй.

Үр дүн:

- Амжилттай label үүсгэсэн entity: 3,974
- Алдаатай entity: 26

### Өгөгдөл хуваах

MMseqs2 ашиглан уургийн дарааллуудыг 30% minimum sequence identity нөхцөлөөр cluster хийсэн.

| Өгөгдлийн хэсэг | Уургийн тоо |
| ----------------------------- | --------------------: |
| Train                         |                 3,041 |
| Validation                    |                   533 |
| Test                          |                   400 |
| Нийт                      |                 3,974 |

Нийт 1,698 cluster үүссэн.

Уургийн дарааллуудыг cluster түвшинд хуваасан. Ингэснээр хоорондоо ижил төстэй уургууд сургалт болон тестийн өгөгдөлд давхар орох эрсдэлийг бууруулсан.

## 4. Feature Extraction

ESM-2 урьдчилан сургагдсан загвар ашигласан.

**Загвар:** `esm2_t6_8M_UR50D`

- Transformer layer: 6
- Embedding dimension: 320
- Ашигласан representation: Layer 6

Уургийн амин хүчил бүрт 320 хэмжээст embedding үүсгэсэн. BOS болон EOS token-уудыг хасаж, зөвхөн амин хүчлийн embedding-ийг ашигласан.

### Window-based Feature

Window size = 7

Residue бүрийн эргэн тойрны 7 embedding-ийг нэгтгэж MLP загварт оруулсан.

\[
320 \times 7 = 2240
\]

Иймээс residue бүрийн оролтын хэмжээ 2,240 feature болсон.

Sequence-ийн эхлэл болон төгсгөлд zero padding ашигласан.

## 5. Ашигласан загварууд

Нийт гурван архитектурыг сургаж, харьцуулсан.

### 5.1 Baseline Windowed MLP

- Input dimension: 2,240
- Hidden layers: 512, 256
- Activation: ReLU
- Dropout: 0.3
- Output classes: 3

### 5.2 Dilated CNN

- Embedding projection: 320 → 256
- Residual dilated convolution blocks
- Dilation rates: 1, 2, 4, 8
- Output classes: 3

### 5.3 CNN + BiLSTM

- CNN projection: 320 → 256
- Residual dilated convolution blocks
- Bidirectional LSTM
- Hidden dimension: 128
- Output classes: 3

### Сургалтын тохиргоо

| Тохиргоо | Утга           |
| ---------------- | ------------------ |
| Optimizer        | AdamW              |
| Learning rate    | 0.001              |
| Weight decay     | 0.0001             |
| Loss function    | Cross Entropy      |
| Early stopping   | Ашигласан |
| Framework        | PyTorch            |

## 6. Туршилтын үр дүн

### Загваруудын Test Q3 Accuracy

| Загвар |          Test Q3 |
| ------------ | ---------------: |
| Baseline MLP | **78.44%** |
| Dilated CNN  |           77.71% |
| CNN + BiLSTM |           77.74% |

Хамгийн өндөр Test Q3 үзүүлэлттэй Baseline MLP загварыг эцсийн prediction загвараар сонгосон.

### Baseline MLP-ийн ангилал тус бүрийн үзүүлэлт

| Ангилал | Precision | Recall | F1-score |
| -------------- | --------: | -----: | -------: |
| H              |    0.7942 | 0.8048 |   0.7994 |
| E              |    0.8073 | 0.7481 |   0.7766 |
| C              |    0.7644 | 0.7966 |   0.7802 |

- Test Q3 Accuracy: 78.44%
- Macro F1-score: 0.7854
- Weighted F1-score: 0.7844

Загварын Q3 Accuracy нь төслийн шаардлагатай 75%-ийн босгыг давсан.

### Class Weighting туршилт

Ангиллуудын тэнцвэргүй байдлыг бууруулах зорилгоор inverse-square-root class weights ашиглан нэмэлт туршилт хийсэн.

Энэхүү туршилтаар E ангиллын validation recall нэмэгдсэн боловч нийт validation Q3 болон macro F1 буурсан.

Иймээс нийт гүйцэтгэлээр Baseline MLP загварыг эцсийн загвараар хэвээр сонгосон.

## 7. Prediction систем

`predict.py` скрипт нь дараах боломжуудтай:

- Нэг уургийн дараалал таамаглах
- Олон уургийн дараалалтай FASTA файл унших
- ESM-2 embedding үүсгэх
- Residue бүрийн H/E/C бүтцийг таамаглах
- Ангилал тус бүрийн probability тооцоолох
- Үр дүнг CSV файлд хадгалах

### CSV гаралтын баганууд

| Багана        | Тайлбар                                 |
| ------------------- | ---------------------------------------------- |
| Protein_ID          | Уургийн дугаар                    |
| Position            | Амин хүчлийн байрлал         |
| Amino_Acid          | Амин хүчлийн тэмдэглэгээ |
| Predicted_Structure | Таамагласан H/E/C бүтэц        |
| H_Probability       | H ангиллын магадлал            |
| E_Probability       | E ангиллын магадлал            |
| C_Probability       | C ангиллын магадлал            |

## 8. Суулгах заавар

Python package-уудыг суулгана.

```bash
python -m pip install torch fair-esm numpy pandas biopython
```

ESM-2 загварын pretrained weights анх ажиллуулах үед татагдаж болно.

Дараах хоёр файлыг нэг хавтсанд байрлуулна.

```text
model/
├── predict.py
└── baseline_mlp_best.pt
```

## 9. Ажиллуулах заавар

### Нэг sequence таамаглах

```bash
python predict.py --seq "MKWVTFISLLFLFSSAYS"
```

### Нэг FASTA файл таамаглах

```bash
python predict.py --fasta protein.fasta
```

### Олон FASTA sequence таамаглах

```bash
python predict.py --fasta test_proteins.fasta --output multi_predictions.csv
```

### Гаралтын файлын нэрийг өөрчлөх

```bash
python predict.py --fasta proteins.fasta --output results.csv
```

## 10. Prediction системийн баталгаажуулалт

Windows CPU болон Google Colab орчны prediction үр дүнг харьцуулж шалгасан.

Туршилтад ашигласан уураг:

- Protein ID: 1E29_1
- Sequence length: 135 residues

Үр дүн:

| Үзүүлэлт               |  Үр дүн |
| ------------------------------ | -----------: |
| Нийт residue               |          135 |
| Ижил prediction            |          135 |
| Зөрүүтэй prediction    |            0 |
| Prediction agreement           |         100% |
| Maximum probability difference | 0.0001036568 |
| Mean probability difference    | 0.0000146909 |

Энэ туршилтаар Windows inference pipeline нь Colab орчны тухайн уургийн prediction-тэй ижил ангиллын үр дүн гаргаж байгааг баталгаажуулсан.

### Олон FASTA sequence-ийн туршилт

- Оролтын уураг: 3
- Амжилттай prediction: 3
- Алдаатай prediction: 0
- Нийт residue: 175

## 11. Системийн хязгаарлалт

- Зөвхөн H, E, C гэсэн гурван ангилал таамаглана.
- Загварын чанар сургалтын өгөгдөл болон бүтцийн label-ийн чанараас хамаарна.
- Одоогийн inference скрипт 1,000 хүртэл амин хүчилтэй дараалал дэмжинэ.
- Windows inference нь CPU ашигладаг.
- Нэг уураг дээрх 100% prediction agreement нь програмын ажиллагааны нийцлийг батална. Харин нийт загварын accuracy-г илэрхийлэхгүй.
- Энэхүү систем бүтэн 3D уургийн бүтцийг таамаглахгүй.

## 12. Дүгнэлт

Энэхүү төслөөр ESM-2 pretrained protein language model болон neural network classifier ашиглан уургийн хоёрдогч бүтцийг таамаглах систем боловсруулсан.

Гурван өөр архитектурыг туршиж харьцуулсан бөгөөд Baseline Windowed MLP загвар Test Q3 Accuracy 78.44% үзүүлэлттэй гарсан. Энэ нь төслийн шаардлагатай 75%-ийн босгыг давсан.

Мөн бэлтгэсэн загварыг Windows орчинд ажиллуулах `predict.py` скрипт боловсруулж, нэг болон олон FASTA sequence-ийг боловсруулан residue түвшний prediction болон probability-г CSV хэлбэрээр гаргах боломжтой болгосон.

---

**Төслийн нэр:** Уургийн хоёрдогч бүтцийг таамаглах систем

**Эцсийн загвар:** ESM-2 + Windowed MLP

**Үнэлгээний хэмжүүр:** Q3 Accuracy

**Эцсийн Test Q3:** 78.44%

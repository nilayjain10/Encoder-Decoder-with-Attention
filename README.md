# English to Hindi Translator

This project is a complete English to Hindi machine translation application with:

- Data preprocessing for parallel text
- Training pipeline for the local translation system
- BLEU score evaluation
- Checkpoint saving and resume support
- Streamlit frontend for interactive translation

The application provides two translation options in the interface:

- `Encoder–Decoder with Attention (best)`
- `Local Encoder–Decoder (LSTM + Attention)`
<img width="953" height="522" alt="image" src="https://github.com/user-attachments/assets/89c13a1d-f452-4f82-84c7-a4bbf1e93b87" />

## Project Structure

```text
mt_project/
├── app.py
├── train.py
├── model.py
├── utils.py
├── requirements.txt
├── README.md
├── Dataset_English_Hindi.csv
└── saved_models/
```

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Dataset

Place the English-Hindi dataset file inside the project folder, for example:

```text
mt_project/Dataset_English_Hindi.csv
```

The training script automatically reads common English/Hindi column names such as:

- `english` / `hindi`
- `en` / `hi`
- `source` / `target`

## Training

Run training from the project folder:

```bash
cd "/Users/karan/Documents/New project/mt_project"
python3 train.py --data_path "/Users/karan/Documents/New project/mt_project/Dataset_English_Hindi.csv"
```

For a faster run:

```bash
python3 train.py --data_path "/Users/karan/Documents/New project/mt_project/Dataset_English_Hindi.csv" --epochs 4 --batch_size 16 --max_rows 3000
```

To continue training from a saved checkpoint:

```bash
python3 train.py --data_path "/Users/karan/Documents/New project/mt_project/Dataset_English_Hindi.csv" --resume
```

## Saved Outputs

Training stores artifacts in `saved_models/`, including:

- `lstm_model.pt`
- `vocab.pt`
- `metrics.json`
- `training_loss.png`

Older checkpoints may also still be present for compatibility.

## Run the App

Start the Streamlit interface with:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## App Features

- English sentence input
- Interactive translation output
- Two selectable translation options
- BLEU score and loss display for the local trained system
- Training loss graph
- Sample translation table

## Notes

- If the local checkpoint is missing, train the project first.
- If training is interrupted, use `--resume` to continue from the last saved checkpoint.
- If GPU memory becomes tight, reduce `batch_size`, `max_rows`, or `hidden_dim`.

## Example Commands

Install and train:

```bash
cd "/Users/karan/Documents/New project/mt_project"
python3 -m pip install -r requirements.txt
python3 train.py --data_path "/Users/karan/Documents/New project/mt_project/Dataset_English_Hindi.csv" --epochs 4 --batch_size 16 --max_rows 3000
```

Run the app:

```bash
streamlit run app.py
```

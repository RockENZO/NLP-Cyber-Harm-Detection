"""Run a BERT classifier smoke check from any working directory."""

import argparse

try:  # `python -m demos.quick_demo`
    from .model_files import ModelFilesError, check_bert_files
except ImportError:  # `python demos/quick_demo.py`
    from model_files import ModelFilesError, check_bert_files


LABELS = [
    "job_scam", "legitimate", "phishing", "popup_scam", "refund_scam",
    "reward_scam", "sms_spam", "ssn_scam", "tech_support_scam",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="Your appointment is confirmed for tomorrow")
    args = parser.parse_args(argv)

    try:
        model_dir, tokenizer_dir = check_bert_files()
    except ModelFilesError as error:
        parser.error(str(error))

    import torch
    from transformers import BertForSequenceClassification, BertTokenizer

    tokenizer = BertTokenizer.from_pretrained(str(tokenizer_dir))
    model = BertForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    inputs = tokenizer(args.text, max_length=128, truncation=True, return_tensors="pt")
    with torch.no_grad():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]
    label_id = int(torch.argmax(probabilities))
    print(f"Label: {LABELS[label_id]}")
    print(f"Model score: {float(probabilities[label_id]):.3f}")
    print("Smoke check only; this score is not calibrated accuracy.")


if __name__ == "__main__":
    main()

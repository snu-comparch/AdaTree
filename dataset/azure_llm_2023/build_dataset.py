"""
Build dataset/azure_llm_2023/question.jsonl from the Azure LLM Inference 2023 'conv' trace.

Source: AzureLLMInferenceDataset2023 (Splitwise, ISCA 2024).
    https://github.com/Azure/AzurePublicDataset  ->  AzureLLMInferenceTrace_conv.csv
    columns: TIMESTAMP, ContextTokens, GeneratedTokens

This script is a *faithful* passthrough of the whole trace: every request is emitted,
no subsampling, no filtering, no guarding. All sanity handling (length floors, KV-cache
limits, etc.) is the responsibility of preprocess_data at load time.

Each output line:
    {
      "question_id": <int, 0-indexed in arrival order>,
      "category":    "azure_conv",
      "offset":      <float, seconds since the first request; first request == 0.0>,
      "input_len":   <int, ContextTokens>,
      "output_len":  <int, GeneratedTokens>
    }
"""

import argparse
import json
import os
import urllib.request

RAW_URL = (
    "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/"
    "data/AzureLLMInferenceTrace_conv.csv"
)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default=os.path.join(here, "AzureLLMInferenceTrace_conv.csv"),
        help="Path to AzureLLMInferenceTrace_conv.csv "
        "(downloaded from the Azure repo if missing).",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(here, "question.jsonl"),
        help="Output question.jsonl path.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"> CSV not found; downloading from {RAW_URL}")
        urllib.request.urlretrieve(RAW_URL, args.csv)

    import pandas as pd

    df = pd.read_csv(args.csv, parse_dates=["TIMESTAMP"])
    df = df.sort_values("TIMESTAMP").reset_index(drop=True)

    t0 = df["TIMESTAMP"].iloc[0]
    offsets = (df["TIMESTAMP"] - t0).dt.total_seconds()

    with open(args.out, "w") as f:
        for i in range(len(df)):
            rec = {
                "question_id": i,
                "category": "azure_conv",
                "offset": round(float(offsets.iloc[i]), 6),
                "input_len": int(df["ContextTokens"].iloc[i]),
                "output_len": int(df["GeneratedTokens"].iloc[i]),
            }
            f.write(json.dumps(rec) + "\n")

    print(f"> Wrote {len(df):,} requests to {args.out}")
    print(f"> Trace span: {offsets.iloc[-1]:.1f} s ({offsets.iloc[-1] / 60:.1f} min)")


if __name__ == "__main__":
    main()

import argparse
import json
import os
import re
from pathlib import Path

JUDGE = "Qwen/Qwen3-32B"
DATASETS = ("math", "gsm8k", "amc", "minerva", "olympiad", "aime2024", "aime2025")


def messages(answer, response):
    return [
        {"role": "system", "content": "You are a math answer checker."},
        {"role": "user", "content": f"Hi, there is a answer: {answer}\n\n, and the ground truth answer is: {response}\n\n, please check whether the answer is correct or not, and return the **only** Yes or No."}
    ]


def accepted(output):
    reply = output.outputs[0]
    text = re.sub(r"^\s*<think>\s*</think>\s*", "", reply.text).strip()
    match = re.fullmatch(r"(yes|no)[.!]?", text, re.IGNORECASE)
    if reply.finish_reason != "stop" or not match:
        raise ValueError("Expected a complete Yes/No verdict from Qwen3-32B")
    return match.group(1).lower() == "yes"


def main():
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    args = parser.parse_args()
    folder = Path(os.environ["STORAGE_PATH"]) / "evaluation" / args.model_name.replace("/", "_")
    judge = LLM(model=os.getenv("RQUEST_JUDGE_PATH") or JUDGE, tensor_parallel_size=4,
                dtype="bfloat16", max_model_len=8192, max_num_batched_tokens=2048)
    tokenizer = judge.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=32)
    results = []
    for dataset in DATASETS:
        rows = json.loads((folder / f"results_{dataset}.json").read_text())[:-1]
        pending = [row for row in rows if row["score"] < 0.5]
        prompts = [tokenizer.apply_chat_template(
            messages(row["answer"], row["response"]), tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        ) for row in pending]
        outputs = judge.generate(prompts, params) if prompts else []
        if len(outputs) != len(pending):
            raise RuntimeError(f"Incomplete judge batch for {dataset}")
        for row, output in zip(pending, outputs):
            if accepted(output):
                row["score"] = 1
        score = round(sum(row["score"] for row in rows) / len(rows) * 100, 2)
        results.append({"model": args.model_name, "dataset": dataset, "score": score,
                        "recheck": {"model": JUDGE,
                                    "temperature": 0.0, "max_tokens": 32, "enable_thinking": False}})
        print(dataset, score, flush=True)
    with open(os.getenv("EVAL_RESULTS_FILE", "final_results.jsonl"), "a") as stream:
        for result in results:
            print(json.dumps(result), file=stream)


if __name__ == "__main__":
    main()

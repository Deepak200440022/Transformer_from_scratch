from datasets import load_dataset

ds = load_dataset("nntsuzu/JESC")["train"]

seen = set()
def unique(x):
    key = x["translation"]["ja"]
    if key in seen:
        return False
    seen.add(key)
    return True

ds = ds.filter(unique)
s = ds.train_test_split(test_size=2000, seed=42)
s["train"].to_json("./jesc_train.jsonl", force_ascii=False)
s["test"].to_json("./jesc_test.jsonl", force_ascii=False)
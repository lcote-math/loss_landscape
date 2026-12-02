#!/usr/bin/env python3
"""Reproduce one exploratory before/after math-RL example with pinned checkpoints.

No training occurs. Models are loaded sequentially. The baseline was already
generally posttrained; "after" means after an additional GSM8K GRPO run.
"""
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import sys
import time
from pathlib import Path


CHECKPOINTS = {'before': {'repo': 'Qwen/Qwen3-0.6B',
            'revision': 'c1899de289a04d12100db370d81485cdf75e47ca',
            'files': [{'file': 'README.md',
                       'bytes': 13965,
                       'sha256': '1ab64a26fcb3b461423b89a433a8c858f1bf8d4086f979cbb3ff878d47cf20e9'},
                      {'file': 'LICENSE',
                       'bytes': 11343,
                       'sha256': '832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e'},
                      {'file': 'config.json',
                       'bytes': 726,
                       'sha256': '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd'},
                      {'file': 'generation_config.json',
                       'bytes': 239,
                       'sha256': '2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2'},
                      {'file': 'tokenizer_config.json',
                       'bytes': 9732,
                       'sha256': 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101'},
                      {'file': 'tokenizer.json',
                       'bytes': 11422654,
                       'sha256': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'},
                      {'file': 'merges.txt',
                       'bytes': 1671853,
                       'sha256': '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5'},
                      {'file': 'vocab.json',
                       'bytes': 2776833,
                       'sha256': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'},
                      {'file': 'model.safetensors',
                       'bytes': 1503300328,
                       'sha256': 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'}]},
 'after': {'repo': 'cmpatino/qwen-grpo-r5',
           'revision': '06c0dac913ec3ca17e3a6418c136be7bf8fcedb8',
           'files': [{'file': 'README.md',
                      'bytes': 4843,
                      'sha256': '0e0e79b621bd64e04626ade2985370f241ca359dc683aaa1a323cb680da5a5b2'},
                     {'file': 'config.json',
                      'bytes': 1417,
                      'sha256': 'b1c00c396ac11932108d0bfbda63b968ae53b1af01b0e460d7cf5dffeabbbaef'},
                     {'file': 'generation_config.json',
                      'bytes': 188,
                      'sha256': 'c72f30063cb03960425d7104ab634e007b407fdab59bf91fecb944ef528bb13e'},
                     {'file': 'tokenizer_config.json',
                      'bytes': 694,
                      'sha256': '04b1682c59acbd057f4c9072297faa73d56fc9de053094c659cdb4c464f58f86'},
                     {'file': 'chat_template.jinja',
                      'bytes': 4077,
                      'sha256': 'b4d28698abae82732da6a74bb08a623934fa81b775aea50908246e9fc1323333'},
                     {'file': 'tokenizer.json',
                      'bytes': 11422650,
                      'sha256': 'be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506'},
                     {'file': 'model.safetensors',
                      'bytes': 2384234968,
                      'sha256': '1159b651a1e50d89ce17d2ea98b664cd182e34b500aeae9a64aeddcbfac42412'}]}}

CASE = {'case_id': 'hard_bakery_06',
 'user_prompt': 'Solve this math problem. Show the three calculations concisely, then end with '
                'ANSWER: <number>.\n'
                '\n'
                'A bakery makes 428 trays of 68 rolls each. It sells 11704 rolls. It puts all the '
                'remaining rolls into bags containing 12 rolls each. How many bags does it fill?',
 'question': 'A bakery makes 428 trays of 68 rolls each. It sells 11704 rolls. It puts all the '
             'remaining rolls into bags containing 12 rolls each. How many bags does it fill?',
 'gold_answer': 1450,
 'exact_arithmetic': ['428 * 68 = 29104', '29104 - 11704 = 17400', '17400 / 12 = 1450'],
 'actual_assistant_prefix': 'We are given:\n'
                            '\n'
                            '- Total number of trays: 428  \n'
                            '- Number of rolls per tray: 68  \n'
                            '- Total number of rolls: $ 428 \\times 68 = 2',
 'recorded_actual_prefix_token_ids': [1654,
                                      525,
                                      2661,
                                      1447,
                                      12,
                                      10657,
                                      1372,
                                      315,
                                      91725,
                                      25,
                                      220,
                                      19,
                                      17,
                                      23,
                                      2303,
                                      12,
                                      5624,
                                      315,
                                      27373,
                                      817,
                                      34688,
                                      25,
                                      220,
                                      21,
                                      23,
                                      2303,
                                      12,
                                      10657,
                                      1372,
                                      315,
                                      27373,
                                      25,
                                      400,
                                      220,
                                      19,
                                      17,
                                      23,
                                      1124,
                                      15136,
                                      220,
                                      21,
                                      23,
                                      284,
                                      220,
                                      17],
 'recorded_before_generation': {'text': 'We are given:\n'
                                        '\n'
                                        '- Total number of trays: 428  \n'
                                        '- Number of rolls per tray: 68  \n'
                                        '- Total number of rolls: $ 428 \\times 68 = 28,984 $  \n'
                                        '- Rolls sold: 11,704  \n'
                                        '- Rolls remaining: $ 28,984 - 11,704 = 17,280 $  \n'
                                        '- Rolls per bag: 12  \n'
                                        '\n'
                                        'We now calculate the number of bags:\n'
                                        '\n'
                                        '$$\n'
                                        '\\frac{17,280}{12} = 1,440\n'
                                        '$$\n'
                                        '\n'
                                        '**Answer:** <1440>',
                                'token_ids': [1654,
                                              525,
                                              2661,
                                              1447,
                                              12,
                                              10657,
                                              1372,
                                              315,
                                              91725,
                                              25,
                                              220,
                                              19,
                                              17,
                                              23,
                                              2303,
                                              12,
                                              5624,
                                              315,
                                              27373,
                                              817,
                                              34688,
                                              25,
                                              220,
                                              21,
                                              23,
                                              2303,
                                              12,
                                              10657,
                                              1372,
                                              315,
                                              27373,
                                              25,
                                              400,
                                              220,
                                              19,
                                              17,
                                              23,
                                              1124,
                                              15136,
                                              220,
                                              21,
                                              23,
                                              284,
                                              220,
                                              17,
                                              23,
                                              11,
                                              24,
                                              23,
                                              19,
                                              400,
                                              2303,
                                              12,
                                              69610,
                                              6088,
                                              25,
                                              220,
                                              16,
                                              16,
                                              11,
                                              22,
                                              15,
                                              19,
                                              2303,
                                              12,
                                              69610,
                                              9664,
                                              25,
                                              400,
                                              220,
                                              17,
                                              23,
                                              11,
                                              24,
                                              23,
                                              19,
                                              481,
                                              220,
                                              16,
                                              16,
                                              11,
                                              22,
                                              15,
                                              19,
                                              284,
                                              220,
                                              16,
                                              22,
                                              11,
                                              17,
                                              23,
                                              15,
                                              400,
                                              2303,
                                              12,
                                              69610,
                                              817,
                                              8968,
                                              25,
                                              220,
                                              16,
                                              17,
                                              18611,
                                              1654,
                                              1431,
                                              11047,
                                              279,
                                              1372,
                                              315,
                                              17899,
                                              1447,
                                              14085,
                                              198,
                                              59,
                                              37018,
                                              90,
                                              16,
                                              22,
                                              11,
                                              17,
                                              23,
                                              15,
                                              15170,
                                              16,
                                              17,
                                              92,
                                              284,
                                              220,
                                              16,
                                              11,
                                              19,
                                              19,
                                              15,
                                              198,
                                              14085,
                                              271,
                                              334,
                                              16141,
                                              66963,
                                              366,
                                              16,
                                              19,
                                              19,
                                              15,
                                              29,
                                              151645]},
 'source_record_file': 'hard_before_generation.jsonl',
 'source_record_file_sha256': '2417a3b056abc62505eeb4b6fd95dd1e232807caf9323dde1b9b6a360b0ae7b8'}

EOS_IDS = [151645, 151643]
PAD_ID = 151643


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def obtain_checkpoint(label, local_directory, cache_directory, offline):
    """Use a pinned HF snapshot, or verify an explicitly supplied local copy."""
    specification = CHECKPOINTS[label]
    if local_directory is None:
        from huggingface_hub import snapshot_download
        directory = Path(snapshot_download(
            repo_id=specification["repo"],
            revision=specification["revision"],
            allow_patterns=[entry["file"] for entry in specification["files"]],
            cache_dir=str(cache_directory) if cache_directory else None,
            local_files_only=offline,
            max_workers=2,
        ))
    else:
        directory = local_directory.resolve()
    for entry in specification["files"]:
        path = directory / entry["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Required checkpoint file is missing: {path}")
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Checkpoint file does not match the recorded pinned snapshot: {path}")
    print(json.dumps({"event": "checkpoint_verified", "label": label, "revision": specification["revision"]}), flush=True)
    return directory


def parse_answer(text):
    # Preserve the raw response alongside this deliberately limited parser.
    clean = text.replace("**", "").replace("<", "").replace(">", "")
    matches = re.findall(r"\bANSWER:\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", clean, flags=re.IGNORECASE)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def generate(model, tokenizer, rendered_context, assistant_prefix, maximum, torch):
    encoded = tokenizer(rendered_context, add_special_tokens=False, return_tensors="pt")
    prompt_ids = encoded["input_ids"][0].tolist()
    encoded = {name: tensor.to(model.device) for name, tensor in encoded.items()}
    started = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            do_sample=False,
            num_beams=1,
            max_new_tokens=maximum,
            use_cache=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            eos_token_id=EOS_IDS,
            pad_token_id=PAD_ID,
        )
    continuation_ids = output[0, len(prompt_ids):].cpu().tolist()
    continuation = tokenizer.decode(continuation_ids, skip_special_tokens=True)
    full_text = assistant_prefix + continuation
    parsed = parse_answer(full_text)
    return {
        "rendered_context": rendered_context,
        "input_token_ids": prompt_ids,
        "assistant_prefix": assistant_prefix,
        "generated_token_ids": continuation_ids,
        "generated_tokens": len(continuation_ids),
        "continuation": continuation,
        "full_assistant_text": full_text,
        "eos": bool(continuation_ids and continuation_ids[-1] in EOS_IDS),
        "max_new_tokens": maximum,
        "parsed_answer": parsed,
        "gold_answer": CASE["gold_answer"],
        "correct": None if parsed is None else parsed == CASE["gold_answer"],
        "seconds": time.monotonic() - started,
        "batch_size": 1,
    }


def score_common_prefix(model, tokenizer, rendered_context, output_directory, label, torch, np):
    encoded = tokenizer(rendered_context, add_special_tokens=False, return_tensors="pt")
    ids = encoded["input_ids"][0].tolist()
    encoded = {name: tensor.to(model.device) for name, tensor in encoded.items()}
    with torch.inference_mode():
        # Project the final hidden state only. The entire vocabulary still enters
        # log-softmax; these probabilities are not renormalized over digits.
        hidden = model.model(**encoded, use_cache=False).last_hidden_state[0, -1]
        logits = model.lm_head(hidden).detach().cpu().double()
        log_probabilities = logits.log_softmax(dim=-1)
        probabilities = log_probabilities.exp()
    arrays = output_directory / f"{label}_common_prefix_full_vocabulary.npz"
    np.savez(arrays, logits=logits.float().numpy(), probabilities=probabilities.numpy(), log_probabilities=log_probabilities.numpy())
    def item(token_id):
        return {
            "token": tokenizer.decode([token_id]),
            "token_id": token_id,
            "logit": logits[token_id].item(),
            "log_probability": log_probabilities[token_id].item(),
            "probability": probabilities[token_id].item(),
        }
    digit_ids = {digit: tokenizer.encode(digit, add_special_tokens=False) for digit in ("8", "9")}
    assert digit_ids == {"8": [23], "9": [24]}, digit_ids
    digits = {digit: item(token_ids[0]) for digit, token_ids in digit_ids.items()}
    return {
        "rendered_context": rendered_context,
        "input_token_ids": ids,
        "assistant_prefix": CASE["actual_assistant_prefix"],
        "full_vocabulary_size": logits.numel(),
        "probability_definition": "temperature-1 softmax over every model vocabulary logit; no top-k/top-p or digit-only renormalization",
        "forward_dtype": "float32",
        "softmax_dtype": "float64",
        "digits": digits,
        "logit_margin_9_minus_8": digits["9"]["logit"] - digits["8"]["logit"],
        "top10": [item(index) for index in torch.topk(logits, 10).indices.tolist()],
        "full_vocabulary_arrays": {"file": arrays.name, "sha256": sha256_file(arrays)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reproduction_output"))
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional Hugging Face cache directory")
    parser.add_argument("--before-dir", type=Path, default=None, help="Optional existing, checksum-verified before checkpoint directory")
    parser.add_argument("--after-dir", type=Path, default=None, help="Optional existing, checksum-verified after checkpoint directory")
    parser.add_argument("--offline", action="store_true", help="Use only existing local directories or pinned cached snapshots")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu", help="cpu (reference default), cuda, or a device such as cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=800, help="Natural-answer budget, identical for both checkpoints")
    parser.add_argument("--continuation-max-new-tokens", type=int, default=300)
    parser.add_argument("--include-digit-patch", action="store_true", help="Also append only the digit9 at the old model's common prefix")
    parser.add_argument("--prepare-only", action="store_true", help="Write the protocol without importing ML libraries, downloading checkpoints, or running inference")
    args = parser.parse_args()
    if min(args.threads, args.max_new_tokens, args.continuation_max_new_tokens) < 1:
        parser.error("Thread count and token budgets must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "purpose": "Portable reproduction of one exploratory arithmetic example, not a held-out benchmark estimate",
        "baseline_definition": "Qwen3-0.6B is already generally posttrained; after refers only to the additional GSM8K GRPO run documented by cmpatino/qwen-grpo-r5",
        "selection": "This example was selected after examining natural answers and teacher-forced scores",
        "case": CASE,
        "checkpoints": CHECKPOINTS,
        "generation": {"do_sample": False, "batch_size": 1, "natural_max_new_tokens": args.max_new_tokens, "continuation_max_new_tokens": args.continuation_max_new_tokens, "end_of_sequence_ids": EOS_IDS, "pad_id": PAD_ID},
        "numerics": {"model_dtype": "float32", "softmax_dtype": "float64", "attention": "sdpa", "device": args.device, "cpu_threads": args.threads, "numerical_caveat": "Runtime, hardware, attention kernels, or thread changes may change last-bit logits and occasionally a greedy trajectory"},
        "intervention_interpretation": "Correcting an intermediate prefix while freezing weights measures sensitivity to that supplied value; it does not prove that the RL update acts only through that value",
        "script_sha256": sha256_file(__file__),
        "python": sys.version,
        "platform": platform.platform(),
    }
    write_json(args.output_dir / "protocol.json", protocol)
    if args.prepare_only:
        print("Protocol prepared. No checkpoint download or model inference was performed.")
        return

    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("This script supports cpu or cuda devices")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    protocol["package_versions"] = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy", "safetensors", "huggingface_hub", "tokenizers", "accelerate")}
    directories = {
        "before": obtain_checkpoint("before", args.before_dir, args.cache_dir, args.offline),
        "after": obtain_checkpoint("after", args.after_dir, args.cache_dir, args.offline),
    }
    tokenizer = AutoTokenizer.from_pretrained(directories["before"], local_files_only=True, trust_remote_code=False)
    messages = [{"role": "user", "content": CASE["user_prompt"]}]
    base_rendering = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tokenizer.chat_template = (directories["after"] / "chat_template.jinja").read_text(encoding="utf-8")
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert prompt == base_rendering, "The before nonthinking template and after template differ"
    assert prompt.endswith("<think>\n\n</think>\n\n"), "Nonthinking generation prompt not preserved"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    actual_prefix = CASE["actual_assistant_prefix"]
    common_context = prompt + actual_prefix
    common_ids = tokenizer.encode(common_context, add_special_tokens=False)
    assert common_ids[:len(prompt_ids)] == prompt_ids
    assert common_ids[len(prompt_ids):] == CASE["recorded_actual_prefix_token_ids"], "Recorded actual-prefix token IDs do not match"
    assert actual_prefix.endswith("428 \\times 68 = 2")
    config = AutoConfig.from_pretrained(directories["before"], local_files_only=True, trust_remote_code=False)
    assert config.rope_theta == 1_000_000
    assert config.tie_word_embeddings
    config.use_cache = True
    protocol["shared_architecture_config"] = config.to_dict()
    protocol["chat_template"] = tokenizer.chat_template
    protocol["prompt_token_ids"] = prompt_ids
    protocol["common_prefix_token_ids"] = common_ids
    protocol["raw_checkpoint_configs"] = {label: json.loads((directory / "config.json").read_text()) for label, directory in directories.items()}
    write_json(args.output_dir / "protocol.json", protocol)

    results = {"protocol_file": "protocol.json", "case_id": CASE["case_id"], "gold_answer": CASE["gold_answer"], "models": {}}
    for label in ("before", "after"):
        print(json.dumps({"event": "loading", "label": label}), flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            directories[label],
            config=copy.deepcopy(config),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to(device).eval()
        model.requires_grad_(False)
        assert model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr(), "Input/output embeddings are not tied"
        model_result = {
            "checkpoint_revision": CHECKPOINTS[label]["revision"],
            "actual_model_config": model.config.to_dict(),
            "unique_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "natural_generation": generate(model, tokenizer, prompt, "", args.max_new_tokens, torch),
        }
        results["models"][label] = model_result
        write_json(args.output_dir / "results.json", results)
        print(json.dumps({"event": "natural_generation_finished", "label": label, "answer": model_result["natural_generation"]["parsed_answer"], "eos": model_result["natural_generation"]["eos"]}), flush=True)
        model_result["common_prefix_next_token"] = score_common_prefix(model, tokenizer, common_context, args.output_dir, label, torch, np)
        model_result["common_prefix_continuation"] = generate(model, tokenizer, common_context, actual_prefix, args.continuation_max_new_tokens, torch)
        if label == "before":
            corrected = actual_prefix[:-1] + "29,104"
            model_result["full_product_prefix_intervention"] = generate(model, tokenizer, prompt + corrected, corrected, args.continuation_max_new_tokens, torch)
            if args.include_digit_patch:
                patched = actual_prefix + "9"
                model_result["one_digit_prefix_intervention"] = generate(model, tokenizer, prompt + patched, patched, args.continuation_max_new_tokens, torch)
        write_json(args.output_dir / f"{label}_results.json", model_result)
        write_json(args.output_dir / "results.json", results)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    before_score = results["models"]["before"]["common_prefix_next_token"]
    after_score = results["models"]["after"]["common_prefix_next_token"]
    assert before_score["input_token_ids"] == after_score["input_token_ids"]
    margin_change = after_score["logit_margin_9_minus_8"] - before_score["logit_margin_9_minus_8"]
    results["comparison"] = {
        "identical_context_token_ids": True,
        "change_in_logit_margin_9_minus_8": margin_change,
        "multiplier_of_odds_9_versus_8": math.exp(margin_change) if margin_change < 700 else None,
        "definition": "p(9)/p(8)=exp(z9-z8); odds use the same complete context in both checkpoints",
    }
    write_json(args.output_dir / "results.json", results)
    print(json.dumps({"event": "complete", "results": str(args.output_dir / "results.json"), "comparison": results["comparison"]}), flush=True)


if __name__ == "__main__":
    main()

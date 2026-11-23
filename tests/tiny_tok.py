"""A small byte-level BPE tokenizer with Qwen2.5's chat template and special tokens (tests only)."""
import gzip, json, os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast

QWEN_TEMPLATE = ("{%- if messages[0]['role'] == 'system' %}{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}"
                 "{%- else %}{{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n' }}{%- endif %}"
                 "{%- for message in messages %}{%- if (message.role == 'user') or (message.role == 'system' and not loop.first) or (message.role == 'assistant') %}"
                 "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}{%- endif %}{%- endfor %}"
                 "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}")

def tiny_tokenizer(vocab=1000, data_root=os.environ.get("PA4_DATA", "/home/claude/ext/atml-pa4-datasets")):
    texts = [json.loads(l)["user_text"] for l in gzip.open(f"{data_root}/data/kv_retrieval/kv_retrieval_cases.jsonl.gz", "rt")][:20]
    texts += [json.loads(l)["input"] + " " + json.loads(l)["answer"] for l in open(f"{data_root}/data/short_form/short_train.jsonl")]
    texts += ["Janet has 3 apples and buys 5 more. How many apples? The answer is 8. #### 8"] * 20
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(texts, tr)
    t = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    t.chat_template = QWEN_TEMPLATE
    return t

import os
import pickle
import datasets
import random
import transformers
import torch

class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids


def get_wikitext2(nsamples, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        testdata = datasets.load_dataset('/data1/xx/xxquant/datasets/wikitext', 'wikitext-2-raw-v1', split='test')
        testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
        return testenc
    else:
        traindata = datasets.load_dataset('/data1/xx/xxquant/datasets/wikitext', 'wikitext-2-raw-v1', split='train')
        traindata = traindata.filter(lambda x: len(x) > 0)
        traindata = traindata.map(lambda x : {'text': x['text'].strip()})
        trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')    
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_c4_new(nsamples, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        # valdata = datasets.load_dataset(
        # './datasets/allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation')
        valdata = datasets.load_dataset(
            "json",data_files='/data1/xx/xxquant/datasets/allenai/c4/en/c4-validation.00000-of-00008.gz',split='train'
        )
        valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
        valenc = valenc.input_ids[:, :(256 * seqlen)]
        valenc = TokenizerWrapper(valenc)
        return valenc
    else:
        # traindata = datasets.load_dataset(
        #     '/data1/xx/xxquant/datasets/allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train')
        traindata = datasets.load_dataset(
            "json",data_files='/data1/xx/xxquant/datasets/allenai/c4/en/c4-train.00000-of-01024.json.gz',split='train'
        )
        trainloader = []
        eos_id = tokenizer.eos_token_id
        for idx in range(nsamples):
            token_ids = []
            while len(token_ids) < seqlen + 1:
                i = random.randint(0, len(traindata) - 1)
                enc = tokenizer(traindata[i]["text"], add_special_tokens=False, return_tensors=None)
                ids = enc.get("input_ids", [])
                if len(ids) == 0:
                    continue
                token_ids.extend(ids)
                if eos_id is not None:
                    token_ids.append(eos_id)

            start = random.randint(0, len(token_ids) - seqlen - 1)
            window = token_ids[start : start + seqlen]
            inp = torch.tensor(window, dtype=torch.long).unsqueeze(0)
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
            if (idx + 1) % 50 == 0:
                print(f"[c4] prepared {idx + 1}/{nsamples} samples (seqlen={seqlen})")
        return trainloader

# def get_c4_new(nsamples, seed, seqlen, tokenizer, eval_mode=False):
#     if eval_mode:
#         # valdata = datasets.load_dataset(
#         # './datasets/allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation')
#         
#         valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
#         valenc = valenc.input_ids[:, :(256 * seqlen)]
#         valenc = TokenizerWrapper(valenc)
#         return valenc
#     else:
#         traindata = datasets.load_dataset(
#             'json', data_files='./datasets/allenai/c4/en/c4-train.00000-of-01024.json.gz', split='train')
#         # random.seed(seed)
#         trainloader = []
#         for _ in range(nsamples):
#             while True:
#                 i = random.randint(0, len(traindata) - 1)
#                 trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
#                 if trainenc.input_ids.shape[1] >= seqlen:
#                     break
#             i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
#             j = i + seqlen
#             inp = trainenc.input_ids[:, i:j]
#             tar = inp.clone()
#             tar[:, :-1] = -100
#             trainloader.append((inp, tar))
#         return trainloader


def get_ptb_new(nsamples, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        testdata = datasets.load_dataset('./datasets/ptb_text_only', 'penn_treebank', split='test')
        testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt')
        return testenc
    else:
        traindata = datasets.load_dataset('./datasets/ptb_text_only', 'penn_treebank', split='train')
        trainenc = tokenizer(" ".join(traindata['sentence']), return_tensors='pt')
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_pile(nsamples, seqlen, tokenizer):
    traindata = datasets.load_dataset("./datasets/pile-val-backup", split="validation")
    trainenc = tokenizer("\n\n".join(traindata['text'][:1000]), return_tensors='pt')
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader


def get_loaders(
    args, name, tokenizer, nsamples=128, seqlen=2048, eval_mode=False
):
    if 'wikitext2' in name:
        dataset = get_wikitext2(nsamples, seqlen, tokenizer, eval_mode)
    elif 'ptb' in name:
        dataset = get_ptb_new(nsamples, seqlen, tokenizer, eval_mode)
    elif 'c4' in name:
        dataset = get_c4_new(nsamples, seqlen, tokenizer, eval_mode)
    elif 'pile' in name:
        dataset = get_pile(nsamples, seqlen, tokenizer)

    if 'c4' in name and eval_mode:
        dataset = dataset.input_ids
        dataset = TokenizerWrapper(dataset)
    return dataset

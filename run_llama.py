from contextlib import nullcontext
import json
import time, random, numpy as np, argparse, sys, re, os
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, f1_score, recall_score, accuracy_score

# change it with respect to the original model
from classifier import LlamaZeroShotClassifier, LlamaEmbeddingClassifier
from advanced_extensions import (
	LlamaPrincipledZeroShotClassifier,
	LlamaAdvancedClassifier,
	build_llrd_param_groups,
	adjust_cosine_warmup_lr,
	compute_rdrop_loss,
	configure_attention_mode,
)
from lora import count_parameters
from llama import Llama, load_pretrained
from optimizer import AdamW
from tokenizer import Tokenizer
from tqdm import tqdm
from typing import Optional


TQDM_DISABLE=False
# fix the random seed
def seed_everything(seed=11711):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.benchmark = False
	torch.backends.cudnn.deterministic = True

# create a custom Dataset Class to be used for the dataloader
class LlamaDataset(Dataset):
	def __init__(self, dataset, args, eos=False):
		self.dataset = dataset
		self.p = args
		self.tokenizer = Tokenizer(max_len=args.max_sentence_len)
		self.eos = eos

	def __len__(self):
		return len(self.dataset)

	def __getitem__(self, idx):
		ele = self.dataset[idx]
		return ele

	def pad_data(self, data):
		sents = [x[0] for x in data]
		labels = [x[1] for x in data]
		encoding = [self.tokenizer.encode(s, bos=True, eos=self.eos) for s in sents]
		max_length_in_batch = max([len(sentence) for sentence in encoding])
		encoding_padded = [sentence + [self.tokenizer.pad_id] * (max_length_in_batch - len(sentence)) for sentence in encoding]
		token_ids = torch.LongTensor(encoding_padded)
		labels = torch.LongTensor(labels)

		return token_ids, labels, sents

	def collate_fn(self, all_data):

		token_ids, labels, sents = self.pad_data(all_data)
		batched_data = {
				'token_ids': token_ids,
				'labels': labels,
				'sents': sents,
			}

		return batched_data


# create the data which is a list of (sentence, label, token for the labels)
def create_data(filename, tokenizer: Tokenizer, flag: str ='train', lower: bool = False, eos: bool = True, prompt_suffix: Optional[str]=None):
	# specify the tokenizer
	num_labels = {}
	data = []

	with open(filename, 'r', encoding='utf-8') as fp:
		for line in fp:
			label, org_sent = line.split(' ||| ')
			if lower:
				org_sent = org_sent.lower()
			sent = org_sent.strip()
			if prompt_suffix is not None:
				sent = f"{sent} {prompt_suffix}"
			tokens = tokenizer.encode(sent, bos=True, eos=eos)
			label = int(label.strip())
			if label not in num_labels:
				num_labels[label] = len(num_labels)
			data.append((sent, label, tokens))
	print(f"load {len(data)} data from {filename}")
	if flag == 'train':
		return data, len(num_labels)
	else:
		return data

# perform model evaluation in terms of the accuracy and f1 score.
def model_eval(dataloader, model, device):
	model.eval() # switch to eval model, will turn off randomness like dropout
	y_true = []
	y_pred = []
	sents = []
	for step, batch in enumerate(tqdm(dataloader, desc=f'eval', disable=TQDM_DISABLE)):
		b_ids, b_labels, b_sents = batch['token_ids'], batch['labels'], batch['sents']

		b_ids = b_ids.to(device)

		logits = model(b_ids)
		logits = logits.detach().cpu().numpy()
		preds = np.argmax(logits, axis=1).flatten()

		b_labels = b_labels.flatten()
		y_true.extend(b_labels)
		y_pred.extend(preds)
		sents.extend(b_sents)

	f1 = f1_score(y_true, y_pred, average='macro')
	acc = accuracy_score(y_true, y_pred)

	return acc, f1, y_pred, y_true, sents

def save_model(model, optimizer, args, config, filepath):
	save_info = {
		'model': model.state_dict(),
		'optim': optimizer.state_dict(),
		'args': args,
		'model_config': config,
		'system_rng': random.getstate(),
		'numpy_rng': np.random.get_state(),
		'torch_rng': torch.random.get_rng_state(),
	}

	torch.save(save_info, filepath)
	print(f"save the model to {filepath}")

def train(args):
	device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
	#### Load data
	# create the data and its corresponding datasets and dataloader
	tokenizer = Tokenizer(args.max_sentence_len)
	train_data, num_labels = create_data(args.train, tokenizer, 'train')
	dev_data = create_data(args.dev, tokenizer, 'valid')

	train_dataset = LlamaDataset(train_data, args)
	dev_dataset = LlamaDataset(dev_data, args)

	train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=args.batch_size,
								  collate_fn=train_dataset.collate_fn)
	dev_dataloader = DataLoader(dev_dataset, shuffle=False, batch_size=args.batch_size,
								collate_fn=dev_dataset.collate_fn)

	#### Init model
	config = {'hidden_dropout_prob': args.hidden_dropout_prob,
			  'pretrained_model_path': args.pretrained_model_path,
			  'num_labels': num_labels,
			  'data_dir': '.',
			  'option': args.option}

	config = SimpleNamespace(**config)

	# initialize the Senetence Classification Model
	model = LlamaEmbeddingClassifier(config)
	model = model.to(device)

	lr = args.lr
	## specify the optimizer
	optimizer = AdamW(model.parameters(), lr=lr)
	best_dev_acc = 0

	## run for the specified number of epochs
	for epoch in tqdm(range(args.epochs)):
		model.train()
		train_loss = 0
		num_batches = 0
		for step, batch in enumerate(tqdm(train_dataloader, desc=f'train-{epoch}', disable=TQDM_DISABLE)):
			b_ids, b_labels, b_sents = batch['token_ids'], batch['labels'], batch['sents']

			b_ids = b_ids.to(device)
			b_labels = b_labels.to(device)

			optimizer.zero_grad()
			logits = model(b_ids)
			loss = F.nll_loss(logits, b_labels.view(-1), reduction='sum') / args.batch_size

			loss.backward()
			optimizer.step()

			train_loss += loss.item()
			num_batches += 1

		train_loss = train_loss / (num_batches)

		train_acc, train_f1, *_ = model_eval(train_dataloader, model, device)
		dev_acc, dev_f1, *_ = model_eval(dev_dataloader, model, device)

		if dev_acc > best_dev_acc:
			best_dev_acc = dev_acc
			save_model(model, optimizer, args, config, args.filepath)

		print(f"epoch {epoch}: train loss :: {train_loss :.3f}, train acc :: {train_acc :.3f}, dev acc :: {dev_acc :.3f}")

def generate_sentence(args, prefix, outfile, max_new_tokens = 75, temperature = 0.0):
	with torch.no_grad():
		device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
		ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float32) if args.use_gpu else nullcontext()
		llama = load_pretrained(args.pretrained_model_path)
		if getattr(args, "use_causal_gen", False):
			configure_attention_mode(llama, use_causal_mask=True)
		llama = llama.to(device)
		print(f"load model from {args.pretrained_model_path}")
		enc = Tokenizer(args.max_sentence_len)

		start_ids = enc.encode(prefix, bos=True, eos=False)
		x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

		# run generation
		with torch.no_grad():
			with ctx:
				y = llama.generate(x, max_new_tokens, temperature=temperature, top_p=getattr(args, "top_p", None))
				sentence = enc.decode(y[0].tolist())
				print(f"Temperature is {temperature}")
				print(sentence)
				print('---------------')
				writer = open(outfile, 'w', encoding='utf-8')
				writer.write(sentence)
				print(f"Wrote generated sentence to {outfile}.")
				writer.close()

def write_predictions_to_file(split: str, outfile: str, acc: float, pred: list[str], sents: list[str]):
	with open(outfile, "w+", encoding='utf-8') as f:
		print(f"{split} acc :: {acc :.3f}")
		for s, p in zip(sents, pred):
			f.write(f"{p} ||| {s}\n")

def test_with_prompting(args):
	assert args.dev_out.endswith("dev-prompting-output.txt"), 'For saving prompting results, please set the dev_out argument as "<dataset>-dev-prompting-output.txt"'
	assert args.test_out.endswith("test-prompting-output.txt"), 'For saving prompting results, please set the test_out argument as "<dataset>-test-prompting-output.txt"'

	with torch.no_grad():

		device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
		#### Load data
		# create the data and its corresponding datasets and dataloader
		tokenizer = Tokenizer(args.max_sentence_len)
		label_names = json.load(open(args.label_names, 'r', encoding='utf-8'))
		_, num_labels = create_data(args.train, tokenizer, 'train')

		#### Init model
		config = {'pretrained_model_path': args.pretrained_model_path,
				'label_names': label_names,
				'num_labels': num_labels,
				'data_dir': '.',
				'option': args.option}

		config = SimpleNamespace(**config)

		if len(label_names) == 2:
			label_name_str = " or ".join(label_names)
		else:
			label_name_str = ", ".join(label_names[:-1]) + ", or " + label_names[-1]
		prompt_suffix=f"Is this movie {label_name_str}? This movie is "
		model = LlamaZeroShotClassifier(config, tokenizer, label_names)
		model = model.to(device)

		dev_data = create_data(args.dev, tokenizer, 'valid', eos=False, prompt_suffix=prompt_suffix)
		dev_dataset = LlamaDataset(dev_data, args, eos=False)
		dev_dataloader = DataLoader(dev_dataset, shuffle=False, batch_size=args.batch_size, collate_fn=dev_dataset.collate_fn)

		test_data = create_data(args.test, tokenizer, 'test', eos=False, prompt_suffix=prompt_suffix)
		test_dataset = LlamaDataset(test_data, args, eos=False)
		test_dataloader = DataLoader(test_dataset, shuffle=False, batch_size=args.batch_size, collate_fn=test_dataset.collate_fn)

		dev_acc, dev_f1, dev_pred, dev_true, dev_sents = model_eval(dev_dataloader, model, device)
		test_acc, test_f1, test_pred, test_true, test_sents = model_eval(test_dataloader, model, device)

		write_predictions_to_file("dev", args.dev_out, dev_acc, dev_pred, dev_sents)
		write_predictions_to_file("test", args.test_out, test_acc, test_pred, test_sents)

def test(args):
	assert args.dev_out.endswith("dev-finetuning-output.txt"), 'For saving finetuning results, please set the dev_out argument as "<dataset>-dev-finetuning-output.txt"'
	assert args.test_out.endswith("test-finetuning-output.txt"), 'For saving finetuning results, please set the test_out argument as "<dataset>-test-finetuning-output.txt"'
	with torch.no_grad():
		device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
		saved = torch.load(args.filepath, weights_only=False)
		config = saved['model_config']
		model = LlamaEmbeddingClassifier(config)
		model.load_state_dict(saved['model'])
		model = model.to(device)
		print(f"load model from {args.filepath}")
		tokenizer = Tokenizer(args.max_sentence_len)
		dev_data = create_data(args.dev, tokenizer, 'valid')
		dev_dataset = LlamaDataset(dev_data, args)
		dev_dataloader = DataLoader(dev_dataset, shuffle=False, batch_size=args.batch_size, collate_fn=dev_dataset.collate_fn)

		test_data = create_data(args.test, tokenizer, 'test')
		test_dataset = LlamaDataset(test_data, args)
		test_dataloader = DataLoader(test_dataset, shuffle=False, batch_size=args.batch_size, collate_fn=test_dataset.collate_fn)

		dev_acc, dev_f1, dev_pred, dev_true, dev_sents = model_eval(dev_dataloader, model, device)
		test_acc, test_f1, test_pred, test_true, test_sents = model_eval(test_dataloader, model, device)
	
		write_predictions_to_file("dev", args.dev_out, dev_acc, dev_pred, dev_sents)
		write_predictions_to_file("test", args.test_out, test_acc, test_pred, test_sents)


class LlamaPromptedClassificationDataset(Dataset):
	# Keeps original sents unchanged for output files while appending prompt_suffix to token_ids
	def __init__(self, dataset, args, prompt_suffix: str = "", eos: bool = False):
		self.dataset = dataset
		self.p = args
		self.tokenizer = Tokenizer(max_len=args.max_sentence_len)
		self.prompt_suffix = prompt_suffix.strip()
		self.eos = eos

	def __len__(self):
		return len(self.dataset)

	def __getitem__(self, idx):
		return self.dataset[idx]

	def collate_fn(self, all_data):
		sents = [x[0] for x in all_data]
		labels = [x[1] for x in all_data]
		texts = [f"{s} {self.prompt_suffix}".strip() if self.prompt_suffix else s for s in sents]
		encoding = [self.tokenizer.encode(t, bos=True, eos=self.eos) for t in texts]
		max_len = max(len(seq) for seq in encoding)
		padded = [seq + [self.tokenizer.pad_id] * (max_len - len(seq)) for seq in encoding]
		return {
			'token_ids': torch.LongTensor(padded),
			'labels': torch.LongTensor(labels),
			'sents': sents,
		}


def test_with_advanced_prompting(args):
	with torch.no_grad():
		device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
		tokenizer = Tokenizer(args.max_sentence_len)
		label_names = json.load(open(args.label_names, 'r', encoding='utf-8'))
		_, num_labels = create_data(args.train, tokenizer, 'train')
		assert len(label_names) == num_labels

		if len(label_names) == 2:
			label_name_str = " or ".join(label_names)
		else:
			label_name_str = ", ".join(label_names[:-1]) + ", or " + label_names[-1]
		prompt_suffix = f"Is this movie {label_name_str}? This movie is"

		model = LlamaPrincipledZeroShotClassifier(
			pretrained_model_path=args.pretrained_model_path,
			tokenizer=tokenizer,
			label_names=label_names,
			prompt_suffix=prompt_suffix,
			use_calibration=(not args.no_calibration),
			device=device,
		)

		dev_raw = create_data(args.dev, tokenizer, 'valid', eos=False)
		test_raw = create_data(args.test, tokenizer, 'test', eos=False)
		dev_ds = LlamaPromptedClassificationDataset(dev_raw, args, prompt_suffix=prompt_suffix, eos=False)
		test_ds = LlamaPromptedClassificationDataset(test_raw, args, prompt_suffix=prompt_suffix, eos=False)
		dev_loader = DataLoader(dev_ds, shuffle=False, batch_size=args.batch_size, collate_fn=dev_ds.collate_fn)
		test_loader = DataLoader(test_ds, shuffle=False, batch_size=args.batch_size, collate_fn=test_ds.collate_fn)

		dev_acc, dev_f1, dev_pred, _, dev_sents = model_eval(dev_loader, model, device)
		test_acc, test_f1, test_pred, _, test_sents = model_eval(test_loader, model, device)
		print(f"[Advanced Prompting] dev acc :: {dev_acc:.4f} (macro-F1: {dev_f1:.4f}) | test acc :: {test_acc:.4f} (macro-F1: {test_f1:.4f})")
		if args.dev_out:
			write_predictions_to_file("dev", args.dev_out, dev_acc, dev_pred, dev_sents)
		if args.test_out:
			write_predictions_to_file("test", args.test_out, test_acc, test_pred, test_sents)


def train_and_eval_advanced(args):
	device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
	amp_dtype = torch.bfloat16 if (args.use_gpu and torch.cuda.is_bf16_supported()) else torch.float32
	amp_ctx = torch.amp.autocast(device_type='cuda', dtype=amp_dtype) if args.use_gpu else nullcontext()

	tokenizer = Tokenizer(args.max_sentence_len)
	train_data, num_labels = create_data(args.train, tokenizer, 'train', eos=False)
	dev_data = create_data(args.dev, tokenizer, 'valid', eos=False)
	test_data = create_data(args.test, tokenizer, 'test', eos=False)

	train_ds = LlamaPromptedClassificationDataset(train_data, args, prompt_suffix=args.prompt_suffix_cls, eos=False)
	dev_ds = LlamaPromptedClassificationDataset(dev_data, args, prompt_suffix=args.prompt_suffix_cls, eos=False)
	test_ds = LlamaPromptedClassificationDataset(test_data, args, prompt_suffix=args.prompt_suffix_cls, eos=False)

	train_loader = DataLoader(train_ds, shuffle=True, batch_size=args.batch_size, collate_fn=train_ds.collate_fn)
	dev_loader = DataLoader(dev_ds, shuffle=False, batch_size=args.batch_size, collate_fn=dev_ds.collate_fn)
	test_loader = DataLoader(test_ds, shuffle=False, batch_size=args.batch_size, collate_fn=test_ds.collate_fn)

	config = SimpleNamespace(
		hidden_dropout_prob=args.hidden_dropout_prob,
		pretrained_model_path=args.pretrained_model_path,
		num_labels=num_labels,
		data_dir='.',
		option=args.option,
		pad_id=tokenizer.pad_id,
		pooling=args.pooling,
		use_lora=args.use_lora,
		lora_r=args.lora_r,
		lora_alpha=args.lora_alpha,
		lora_dropout=args.lora_dropout,
		use_causal_mask=(not args.disable_causal_mask),
	)

	model = LlamaAdvancedClassifier(config).to(device)
	trainable_p, total_p, pct_p = count_parameters(model)
	print(f"[Advanced Model] Trainable params: {trainable_p:,} / {total_p:,} ({pct_p:.2f}%)")

	if args.use_lora:
		param_groups = [
			{
				"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in ("bias", "pool_norm"))],
				"lr": args.lr,
				"initial_lr": args.lr,
				"weight_decay": args.weight_decay,
			},
			{
				"params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in ("bias", "pool_norm"))],
				"lr": args.lr,
				"initial_lr": args.lr,
				"weight_decay": 0.0,
			},
		]
	else:
		param_groups = build_llrd_param_groups(
			model,
			base_lr=args.lr,
			head_lr_mult=args.head_lr_mult,
			weight_decay=args.weight_decay,
			layer_decay=args.llrd_decay,
		)

	optimizer = AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
	total_steps = max(1, len(train_loader) * args.epochs)
	warmup_steps = int(total_steps * args.warmup_ratio)
	global_step = 0
	best_dev_acc = -1.0

	for epoch in range(args.epochs):
		model.train()
		total_loss = 0.0
		num_batches = 0
		for batch in tqdm(train_loader, desc=f'adv-train-{epoch}', disable=TQDM_DISABLE):
			b_ids = batch['token_ids'].to(device)
			b_labels = batch['labels'].to(device).view(-1)

			adjust_cosine_warmup_lr(optimizer, global_step, total_steps, warmup_steps)
			optimizer.zero_grad()

			with amp_ctx:
				log_probs1 = model(b_ids)
				if args.rdrop_alpha > 0.0:
					log_probs2 = model(b_ids)
					loss = compute_rdrop_loss(
						log_probs1,
						log_probs2,
						b_labels,
						rdrop_alpha=args.rdrop_alpha,
						label_smoothing=args.label_smoothing,
					)
				else:
					loss = compute_rdrop_loss(
						log_probs1,
						log_probs1,
						b_labels,
						rdrop_alpha=0.0,
						label_smoothing=args.label_smoothing,
					)

			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
			optimizer.step()

			total_loss += loss.item()
			num_batches += 1
			global_step += 1

		avg_loss = total_loss / max(num_batches, 1)
		with torch.no_grad(), amp_ctx:
			train_acc, train_f1, *_ = model_eval(train_loader, model, device)
			dev_acc, dev_f1, *_ = model_eval(dev_loader, model, device)

		if dev_acc > best_dev_acc:
			best_dev_acc = dev_acc
			save_model(model, optimizer, args, config, args.filepath)

		print(
			f"epoch {epoch}: train loss :: {avg_loss:.3f}, train acc :: {train_acc:.3f}, dev acc :: {dev_acc:.3f}, dev f1 :: {dev_f1:.3f}"
		)

	# Evaluate best checkpoint
	with torch.no_grad(), amp_ctx:
		saved = torch.load(args.filepath, weights_only=False)
		best_model = LlamaAdvancedClassifier(saved['model_config']).to(device)
		best_model.load_state_dict(saved['model'])
		dev_acc, dev_f1, dev_pred, _, dev_sents = model_eval(dev_loader, best_model, device)
		test_acc, test_f1, test_pred, _, test_sents = model_eval(test_loader, best_model, device)
		print(f"[Best Advanced] dev acc :: {dev_acc:.4f} (F1: {dev_f1:.4f}) | test acc :: {test_acc:.4f} (F1: {test_f1:.4f})")
		write_predictions_to_file("dev", args.dev_out, dev_acc, dev_pred, dev_sents)
		write_predictions_to_file("test", args.test_out, test_acc, test_pred, test_sents)


def evaluate_ensemble_models(args):
	# Average predicted class probabilities across checkpoints listed in --ensemble_ckpts
	with torch.no_grad():
		device = torch.device('cuda') if args.use_gpu else torch.device('cpu')
		amp_dtype = torch.bfloat16 if (args.use_gpu and torch.cuda.is_bf16_supported()) else torch.float32
		amp_ctx = torch.amp.autocast(device_type='cuda', dtype=amp_dtype) if args.use_gpu else nullcontext()

		ckpt_paths = [p.strip() for p in args.ensemble_ckpts.split(',') if p.strip()]
		assert len(ckpt_paths) >= 2, "Provide at least 2 comma-separated checkpoints in --ensemble_ckpts"

		models = []
		for cp in ckpt_paths:
			saved = torch.load(cp, weights_only=False)
			m = LlamaAdvancedClassifier(saved['model_config']).to(device)
			m.load_state_dict(saved['model'])
			m.eval()
			models.append(m)

		tokenizer = Tokenizer(args.max_sentence_len)
		dev_data = create_data(args.dev, tokenizer, 'valid', eos=False)
		test_data = create_data(args.test, tokenizer, 'test', eos=False)
		dev_ds = LlamaPromptedClassificationDataset(dev_data, args, prompt_suffix=args.prompt_suffix_cls, eos=False)
		test_ds = LlamaPromptedClassificationDataset(test_data, args, prompt_suffix=args.prompt_suffix_cls, eos=False)
		dev_loader = DataLoader(dev_ds, shuffle=False, batch_size=args.batch_size, collate_fn=dev_ds.collate_fn)
		test_loader = DataLoader(test_ds, shuffle=False, batch_size=args.batch_size, collate_fn=test_ds.collate_fn)

		def eval_split(loader):
			y_true, y_pred, sents = [], [], []
			for batch in tqdm(loader, desc='ens-eval', disable=TQDM_DISABLE):
				b_ids = batch['token_ids'].to(device)
				with amp_ctx:
					probs_sum = None
					for m in models:
						probs = m(b_ids).exp()
						probs_sum = probs if probs_sum is None else (probs_sum + probs)
					avg_probs = probs_sum / float(len(models))
				preds = np.argmax(avg_probs.float().cpu().numpy(), axis=1).flatten()
				y_true.extend(batch['labels'].flatten().tolist())
				y_pred.extend(preds.tolist())
				sents.extend(batch['sents'])
			acc = accuracy_score(y_true, y_pred)
			f1 = f1_score(y_true, y_pred, average='macro')
			return acc, f1, y_pred, sents

		dev_acc, dev_f1, dev_pred, dev_sents = eval_split(dev_loader)
		test_acc, test_f1, test_pred, test_sents = eval_split(test_loader)
		print(f"[Ensemble] dev acc :: {dev_acc:.4f} (F1: {dev_f1:.4f}) | test acc :: {test_acc:.4f} (F1: {test_f1:.4f})")
		write_predictions_to_file("dev", args.dev_out, dev_acc, dev_pred, dev_sents)
		write_predictions_to_file("test", args.test_out, test_acc, test_pred, test_sents)

def get_args():
	parser = argparse.ArgumentParser()
	parser.add_argument("--train", type=str, default="data/cfimdb-train.txt")
	parser.add_argument("--dev", type=str, default="data/cfimdb-dev.txt")
	parser.add_argument("--test", type=str, default="data/cfimdb-test.txt")
	parser.add_argument("--label-names", type=str, default="data/cfimdb-label-mapping.json")
	parser.add_argument("--pretrained-model-path", type=str, default="stories42M.pt")
	parser.add_argument("--max_sentence_len", type=int, default=None)
	parser.add_argument("--seed", type=int, default=1337)
	parser.add_argument("--epochs", type=int, default=5)
	parser.add_argument("--option", type=str,
						help='prompt: the Llama parameters are frozen; finetune: Llama parameters are updated; advanced_prompt / advanced / ensemble: extension modes',
						choices=('generate', 'prompt', 'finetune', 'advanced_prompt', 'advanced', 'ensemble'), default="generate")
	parser.add_argument("--use_gpu", action='store_true')
	parser.add_argument("--generated_sentence_low_temp_out", type=str, default="generated-sentence-temp-0.txt")
	parser.add_argument("--generated_sentence_high_temp_out", type=str, default="generated-sentence-temp-1.txt")
	parser.add_argument("--dev_out", type=str, default="cfimdb-dev-prompting-output.txt")
	parser.add_argument("--test_out", type=str, default="cfimdb-test-prompting-output.txt")

	# hyper parameters
	parser.add_argument("--batch_size", help='sst: 64, cfimdb: 8 can fit a 12GB GPU', type=int, default=8)
	parser.add_argument("--hidden_dropout_prob", type=float, default=0.3)
	parser.add_argument("--lr", type=float, help="learning rate, default lr for 'pretrain': 1e-3, 'finetune': 1e-5",
						default=2e-5)

	# Optional arguments for advanced extensions (defaults preserve original behavior)
	parser.add_argument("--use_lora", action='store_true', help="Use LoRA parameter-efficient fine-tuning")
	parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
	parser.add_argument("--lora_alpha", type=float, default=32.0, help="LoRA scaling alpha")
	parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA input dropout")
	parser.add_argument("--pooling", type=str, choices=('last', 'mean', 'last_mean'), default='last_mean')
	parser.add_argument("--rdrop_alpha", type=float, default=0.5, help="R-Drop symmetric KL regularization weight")
	parser.add_argument("--label_smoothing", type=float, default=0.05, help="Cross-entropy label smoothing")
	parser.add_argument("--weight_decay", type=float, default=0.01, help="Decoupled weight decay")
	parser.add_argument("--llrd_decay", type=float, default=0.9, help="Layer-wise learning rate decay factor")
	parser.add_argument("--head_lr_mult", type=float, default=5.0, help="Classification head LR multiplier")
	parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Linear warmup fraction")
	parser.add_argument("--prompt_suffix_cls", type=str, default="Overall sentiment:", help="Task prompt suffix")
	parser.add_argument("--disable_causal_mask", action='store_true', help="Disable causal mask in advanced mode")
	parser.add_argument("--no_calibration", action='store_true', help="Disable contextual calibration in advanced_prompt")
	parser.add_argument("--top_p", type=float, default=None, help="Optional nucleus sampling threshold for generation")
	parser.add_argument("--use_causal_gen", action='store_true', help="Enable causal mask during generation")
	parser.add_argument("--save_tag", type=str, default="", help="Optional tag for checkpoint filename")
	parser.add_argument("--ensemble_ckpts", type=str, default="", help="Comma-separated checkpoint paths for ensemble mode")

	args = parser.parse_args()
	print(f"args: {vars(args)}")
	return args

if __name__ == "__main__":
	args = get_args()
	tag = f"-{args.save_tag}" if args.save_tag else ""
	args.filepath = f'{args.option}-{args.epochs}-{args.lr}{tag}.pt' # save path
	seed_everything(args.seed)  # fix the seed for reproducibility

	if args.option == "generate":
		# Step 1
		# Complete this sentence to test your implementation!
		prefix = "I have wanted to see this thriller for a while, and it didn't disappoint. Keanu Reeves, playing the hero John Wick, is"
		generate_sentence(args, prefix, args.generated_sentence_low_temp_out, max_new_tokens=75, temperature=0.0)
		generate_sentence(args, prefix, args.generated_sentence_high_temp_out, max_new_tokens=75, temperature=1.0)
	elif args.option == "prompt":
		# Step 2
		# Solve this task with prompted language modeling
		test_with_prompting(args)
	elif args.option == "finetune":
		# Step 3
		# Finetune a classification model
		train(args)

		# Step 4
		# Evaluate your model on the dev and test sets
		test(args)
	elif args.option == "advanced_prompt":
		test_with_advanced_prompting(args)
	elif args.option == "advanced":
		train_and_eval_advanced(args)
	elif args.option == "ensemble":
		evaluate_ensemble_models(args)
	else:
		raise ValueError(f"Invalid option: {args.option}")
# https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py
import sys
import ujson as json
import re
import string
from collections import Counter
import argparse
import csv
import math

def normalize_answer(s):

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0)

    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

def update_answer(metrics, prediction, gold):
    em = exact_match_score(prediction, gold)
    f1, prec, recall = f1_score(prediction, gold)
    metrics['em'] += float(em)
    metrics['f1'] += f1
    metrics['prec'] += prec
    metrics['recall'] += recall
    return em, prec, recall

def update_sp(metrics, prediction, gold):
    cur_sp_pred = set(map(tuple, prediction))
    gold_sp_pred = set(map(tuple, gold))
    tp, fp, fn = 0, 0, 0
    for e in cur_sp_pred:
        if e in gold_sp_pred:
            tp += 1
        else:
            fp += 1
    for e in gold_sp_pred:
        if e not in cur_sp_pred:
            fn += 1
    prec = 1.0 * tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = 1.0 * tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * recall / (prec + recall) if prec + recall > 0 else 0.0
    em = 1.0 if fp + fn == 0 else 0.0
    metrics['sp_em'] += em
    metrics['sp_f1'] += f1
    metrics['sp_prec'] += prec
    metrics['sp_recall'] += recall
    return em, prec, recall

def eval(gold_file, prediction_file, eval_subset=False):
    with open(prediction_file) as f:
        prediction = json.load(f)
    with open(gold_file) as f:
        gold = json.load(f)

    # Only evaluate samples with both answer and supporting-fact predictions
    if eval_subset:
        valid_ids = set(prediction['answer']) & set(prediction['sp'])
        gold = [dp for dp in gold if dp['_id'] in valid_ids]

    print(f"Evaluating {len(gold)} samples")

    metrics = {
        'em': 0, 'f1': 0, 'prec': 0, 'recall': 0,
        'sp_em': 0, 'sp_f1': 0, 'sp_prec': 0, 'sp_recall': 0,
        'joint_em': 0, 'joint_f1': 0, 'joint_prec': 0, 'joint_recall': 0
    }

    for dp in gold:
        cur_id = dp['_id']

        em, prec, recall = update_answer(
            metrics, prediction['answer'][cur_id], dp['answer']
        )

        sp_em, sp_prec, sp_recall = update_sp(
            metrics, prediction['sp'][cur_id], dp['supporting_facts']
        )

        joint_prec = prec * sp_prec
        joint_recall = recall * sp_recall

        joint_f1 = (
            2 * joint_prec * joint_recall / (joint_prec + joint_recall)
            if joint_prec + joint_recall > 0 else 0.
        )
        joint_em = em * sp_em

        metrics['joint_em'] += joint_em
        metrics['joint_f1'] += joint_f1
        metrics['joint_prec'] += joint_prec
        metrics['joint_recall'] += joint_recall

    N = len(gold)
    if N == 0:
        print("No matching samples found.")
        return None

    for k in metrics:
        metrics[k] /= N

    return metrics, N, {str(dp['_id']) for dp in gold}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gold_file', type=str, help='Path to gold JSON file')
    parser.add_argument('--prediction_file', type=str, help='Path to prediction JSON file')
    parser.add_argument(
        '--eval_subset',
        action='store_true',
        help='Evaluate only samples with both answer and supporting-fact predictions'
    )
    parser.add_argument('--output_csv', type=str, help='Append the evaluation result to this CSV file')
    parser.add_argument('--split', default='', help='Dataset split label for the CSV row')
    parser.add_argument('--method', default='', help='Retrieval method label for the CSV row')
    parser.add_argument('--rerank', default='', help='Reranking setting for the CSV row')
    parser.add_argument('--hops', default='', help='Hop count label for the CSV row')
    parser.add_argument(
        '--latency_file',
        help='JSONL latency log produced alongside the prediction file'
    )

    args = parser.parse_args()

    result = eval(args.gold_file, args.prediction_file, args.eval_subset)
    if result is not None:
        metrics, sample_count, evaluated_ids = result
        if args.output_csv:
            latencies = []
            if args.latency_file:
                with open(args.latency_file, encoding='utf-8') as latency_file:
                    for line in latency_file:
                        if not line.strip():
                            continue
                        attempt = json.loads(line)
                        if (
                            attempt.get('status') == 'success'
                            and str(attempt.get('id')) in evaluated_ids
                        ):
                            latencies.append(float(attempt['latency_seconds']))

            latency_mean = sum(latencies) / len(latencies) if latencies else ''
            latency_std = (
                math.sqrt(sum((value - latency_mean) ** 2 for value in latencies) / len(latencies))
                if latencies else ''
            )
            fields = [
                'split', 'method', 'rerank', 'hops', 'samples',
                'e2e_latency_mean_seconds', 'e2e_latency_std_seconds', *metrics.keys()
            ]
            with open(args.output_csv, 'a', newline='') as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=fields)
                if csv_file.tell() == 0:
                    writer.writeheader()
                writer.writerow({
                    'split': args.split,
                    'method': args.method,
                    'rerank': args.rerank,
                    'hops': args.hops,
                    'samples': sample_count,
                    'e2e_latency_mean_seconds': latency_mean,
                    'e2e_latency_std_seconds': latency_std,
                    **metrics,
                })
        else:
            print(metrics)

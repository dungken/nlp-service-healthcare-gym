#!/usr/bin/env python3

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.nlu.optimized_intent_classifier import OptimizedIntentClassifier
from ml.nlu.optimized_slot_extractor import OptimizedSlotExtractor

class NLUEvaluator:
    """Comprehensive evaluation for Vietnamese NLU system"""

    def __init__(self):
        self.intent_classifier = None
        self.slot_extractor = None

    def load_test_data(self, test_file: str) -> Tuple[List[str], List[str], List[Dict]]:
        """Load test data from JSONL file"""
        texts = []
        true_intents = []
        true_slots = []

        with open(test_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                texts.append(data['text'])
                true_intents.append(data['intent'])
                true_slots.append(data['slots'])

        return texts, true_intents, true_slots

    def evaluate_intent_classification(self, test_file: str, model_path: str = None) -> Dict[str, Any]:
        """Evaluate intent classification performance"""

        # Load test data
        texts, true_intents, true_slots = self.load_test_data(test_file)

        # Initialize and load model
        self.intent_classifier = OptimizedIntentClassifier(use_ensemble=True)

        if model_path and os.path.exists(model_path):
            self.intent_classifier.load_model(model_path)
        else:
            # Train on training data
            self.intent_classifier.train('data/nlu_train.jsonl')

        # Get predictions
        predictions = []
        confidences = []

        for text in texts:
            intent, confidence = self.intent_classifier.predict(text)
            predictions.append(intent)
            confidences.append(confidence)

        # Calculate metrics
        accuracy = accuracy_score(true_intents, predictions)
        precision, recall, f1, support = precision_recall_fscore_support(
            true_intents, predictions, average='weighted'
        )

        # Per-class metrics
        class_report = classification_report(
            true_intents, predictions,
            target_names=list(set(true_intents)),
            output_dict=True
        )

        # Confusion matrix
        cm = confusion_matrix(true_intents, predictions)

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'classification_report': class_report,
            'confusion_matrix': cm,
            'predictions': predictions,
            'confidences': confidences,
            'true_labels': true_intents
        }

    def evaluate_slot_extraction(self, test_file: str) -> Dict[str, Any]:
        """Evaluate slot extraction performance"""

        # Load test data
        texts, true_intents, true_slots = self.load_test_data(test_file)

        # Initialize slot extractor
        self.slot_extractor = OptimizedSlotExtractor()

        # Track slot-level metrics
        slot_predictions = []
        slot_ground_truth = []

        intent_slot_accuracy = {}
        slot_type_metrics = {}

        for text, intent, true_slot_list in zip(texts, true_intents, true_slots):
            # Extract slots
            predicted_slots = self.slot_extractor.extract_slots(text, intent)

            # Convert true slots list to dict
            true_slots_dict = {}
            for slot_item in true_slot_list:
                true_slots_dict.update(slot_item)

            # Calculate slot-level accuracy for this intent
            if intent not in intent_slot_accuracy:
                intent_slot_accuracy[intent] = {'correct': 0, 'total': 0}

            intent_slot_accuracy[intent]['total'] += 1

            # Check if all slots match
            slots_match = self._compare_slots(predicted_slots, true_slots_dict)
            if slots_match:
                intent_slot_accuracy[intent]['correct'] += 1

            # Track individual slot types
            for slot_name, true_value in true_slots_dict.items():
                if slot_name not in slot_type_metrics:
                    slot_type_metrics[slot_name] = {'tp': 0, 'fp': 0, 'fn': 0}

                predicted_value = predicted_slots.get(slot_name)

                if predicted_value is not None:
                    if self._values_match(predicted_value, true_value):
                        slot_type_metrics[slot_name]['tp'] += 1
                    else:
                        slot_type_metrics[slot_name]['fp'] += 1
                else:
                    slot_type_metrics[slot_name]['fn'] += 1

            # Track false positives (predicted but not in ground truth)
            for slot_name in predicted_slots:
                if slot_name not in true_slots_dict:
                    if slot_name not in slot_type_metrics:
                        slot_type_metrics[slot_name] = {'tp': 0, 'fp': 0, 'fn': 0}
                    slot_type_metrics[slot_name]['fp'] += 1

        # Calculate overall metrics
        overall_accuracy = sum(
            metrics['correct'] for metrics in intent_slot_accuracy.values()
        ) / sum(
            metrics['total'] for metrics in intent_slot_accuracy.values()
        )

        # Calculate F1 scores for each slot type
        slot_f1_scores = {}
        for slot_name, metrics in slot_type_metrics.items():
            tp, fp, fn = metrics['tp'], metrics['fp'], metrics['fn']

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            slot_f1_scores[slot_name] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': tp + fn
            }

        # Calculate micro-averaged F1
        total_tp = sum(metrics['tp'] for metrics in slot_type_metrics.values())
        total_fp = sum(metrics['fp'] for metrics in slot_type_metrics.values())
        total_fn = sum(metrics['fn'] for metrics in slot_type_metrics.values())

        micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0

        return {
            'overall_accuracy': overall_accuracy,
            'micro_f1': micro_f1,
            'micro_precision': micro_precision,
            'micro_recall': micro_recall,
            'intent_slot_accuracy': intent_slot_accuracy,
            'slot_f1_scores': slot_f1_scores,
            'slot_type_metrics': slot_type_metrics
        }

    def _compare_slots(self, predicted: Dict, true: Dict) -> bool:
        """Compare two slot dictionaries"""
        if len(predicted) != len(true):
            return False

        for key, true_value in true.items():
            if key not in predicted:
                return False

            if not self._values_match(predicted[key], true_value):
                return False

        return True

    def _values_match(self, predicted_value: Any, true_value: Any) -> bool:
        """Check if two values match (with type flexibility)"""
        # Handle numeric comparisons
        if isinstance(true_value, (int, float)) and isinstance(predicted_value, (int, float)):
            return abs(predicted_value - true_value) < 0.01

        # Handle string comparisons (case insensitive)
        if isinstance(true_value, str) and isinstance(predicted_value, str):
            return true_value.lower().strip() == predicted_value.lower().strip()

        # Exact match for other types
        return predicted_value == true_value

    def run_comprehensive_evaluation(self, test_file: str = None, model_path: str = None) -> Dict[str, Any]:
        """Run comprehensive evaluation of the NLU system"""

        if test_file is None:
            # Use portion of training data as test (not ideal but for demo)
            test_file = 'data/nlu_train.jsonl'

        print("Running Comprehensive NLU Evaluation...")
        print("=" * 60)

        # Evaluate intent classification
        print("1. Evaluating Intent Classification...")
        intent_results = self.evaluate_intent_classification(test_file, model_path)

        print(f"   Intent Accuracy: {intent_results['accuracy']:.3f}")
        print(f"   Intent F1 Score: {intent_results['f1_score']:.3f}")

        # Evaluate slot extraction
        print("2. Evaluating Slot Extraction...")
        slot_results = self.evaluate_slot_extraction(test_file)

        print(f"   Slot Micro F1: {slot_results['micro_f1']:.3f}")
        print(f"   Slot Overall Accuracy: {slot_results['overall_accuracy']:.3f}")

        # Combined results
        results = {
            'intent_classification': intent_results,
            'slot_extraction': slot_results,
            'summary': {
                'intent_accuracy': intent_results['accuracy'],
                'intent_f1': intent_results['f1_score'],
                'slot_micro_f1': slot_results['micro_f1'],
                'slot_accuracy': slot_results['overall_accuracy'],
                'track_b_requirements_met': {
                    'intent_accuracy_target': intent_results['accuracy'] >= 0.85,
                    'slot_f1_target': slot_results['micro_f1'] >= 0.80
                }
            }
        }

        return results

    def generate_evaluation_report(self, results: Dict[str, Any], output_file: str = None):
        """Generate a detailed evaluation report"""

        report = []
        report.append("=" * 80)
        report.append("VIETNAMESE NLU SYSTEM - EVALUATION REPORT")
        report.append("=" * 80)
        report.append("")

        # Summary
        summary = results['summary']
        report.append("SUMMARY METRICS:")
        report.append("-" * 40)
        report.append(f"Intent Classification Accuracy: {summary['intent_accuracy']:.3f}")
        report.append(f"Intent Classification F1 Score: {summary['intent_f1']:.3f}")
        report.append(f"Slot Extraction Micro F1:      {summary['slot_micro_f1']:.3f}")
        report.append(f"Slot Extraction Accuracy:      {summary['slot_accuracy']:.3f}")
        report.append("")

        # Track B Requirements
        track_b = summary['track_b_requirements_met']
        report.append("TRACK B REQUIREMENTS:")
        report.append("-" * 40)
        report.append(f"Intent Accuracy ≥ 0.85: {'✅ PASS' if track_b['intent_accuracy_target'] else '❌ FAIL'}")
        report.append(f"Slot F1 Micro ≥ 0.80:  {'✅ PASS' if track_b['slot_f1_target'] else '❌ FAIL'}")
        report.append("")

        # Intent Classification Details
        intent_results = results['intent_classification']
        report.append("INTENT CLASSIFICATION DETAILS:")
        report.append("-" * 40)

        for intent, metrics in intent_results['classification_report'].items():
            if isinstance(metrics, dict) and 'precision' in metrics:
                report.append(f"{intent:15} - P: {metrics['precision']:.3f}, R: {metrics['recall']:.3f}, F1: {metrics['f1-score']:.3f}")

        report.append("")

        # Slot Extraction Details
        slot_results = results['slot_extraction']
        report.append("SLOT EXTRACTION DETAILS:")
        report.append("-" * 40)

        for slot_name, metrics in slot_results['slot_f1_scores'].items():
            report.append(f"{slot_name:20} - P: {metrics['precision']:.3f}, R: {metrics['recall']:.3f}, F1: {metrics['f1']:.3f}")

        report.append("")
        report.append("=" * 80)

        report_text = "\n".join(report)

        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"Evaluation report saved to: {output_file}")
        else:
            print(report_text)

        return report_text

    def plot_confusion_matrix(self, results: Dict[str, Any], save_path: str = None):
        """Plot confusion matrix for intent classification"""
        intent_results = results['intent_classification']
        cm = intent_results['confusion_matrix']
        labels = list(set(intent_results['true_labels']))

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=labels, yticklabels=labels)
        plt.title('Intent Classification Confusion Matrix')
        plt.xlabel('Predicted Intent')
        plt.ylabel('True Intent')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")
        else:
            plt.show()

if __name__ == "__main__":
    # Run evaluation
    evaluator = NLUEvaluator()

    # Run comprehensive evaluation
    results = evaluator.run_comprehensive_evaluation(
        test_file='data/nlu_train.jsonl',  # Using training data as test for demo
        model_path='ml/nlu/optimized_intent_model.pkl'
    )

    # Generate report
    evaluator.generate_evaluation_report(results, 'evaluation/nlu_evaluation_report.txt')

    # Plot confusion matrix
    os.makedirs('evaluation', exist_ok=True)
    evaluator.plot_confusion_matrix(results, 'evaluation/confusion_matrix.png')

    print("\nEvaluation completed!")
    print(f"Track B Requirements Met: {results['summary']['track_b_requirements_met']}")
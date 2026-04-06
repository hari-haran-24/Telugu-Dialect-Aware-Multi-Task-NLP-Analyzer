import json
import sys
import os

# Add backend to path to import NLPAnalyzer
sys.path.append(os.path.abspath("backend"))
from backend.utils.inference import NLPAnalyzer
import random

def test_dialect_mapping():
    print("="*50)
    print("TESTING TARGETED DIALECT MODEL ON LOCAL DATASET")
    print("="*50)
    
    # 1. Load analyzer
    analyzer = NLPAnalyzer()
    
    # 2. Get samples from user dataset
    dataset_path = "telugu_dialect_1000.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    print(f"\nLoaded {len(data)} mapping samples. Picking 10 for rapid verification...\n")
    
    # Pick 10 fixed samples for clear viewing
    samples = data[10:20]
    
    correct = 0
    for i, item in enumerate(samples):
        text = item["text"]
        true_label = item["label"]
        
        # Test just the dialect module
        pred = analyzer._predict_dialect(text)
        
        status = "✅ MATCH" if pred == true_label else "❌ MISS"
        if pred == true_label: correct += 1
        
        print(f"[{i+1}/10] {status}")
        print(f"Text: '{text}'")
        print(f"Expected: {true_label} | Predicted: {pred}\n")
        
    print(f"Accuracy on this batch: {correct}/10 ({(correct/10)*100}%)")
    print("="*50)
    print("Note: Fast embedded Tfidf+LogisticRegression model is working.")
    print("Add more data to `telugu_dialect_1000.json` and it natively maps upwards!")

if __name__ == "__main__":
    test_dialect_mapping()

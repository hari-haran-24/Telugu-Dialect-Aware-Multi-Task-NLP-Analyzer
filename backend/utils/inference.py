import os
import json
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from .preprocessing import normalize_telugu_text

class NLPAnalyzer:
    def __init__(self):
        print("Loading Pretrained Multi-Lingual Models into Memory... This may take a minute!")
        
        # 1. Zero-shot models for Topic and Toxicity ONLY
        # We explicitly keep Dialect separated from these as requested!
        self.zs_classifier = pipeline(
            "zero-shot-classification", 
            model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
        )
        
        # 2. Real Multilingual NER model
        self.ner_pipeline = pipeline(
            "token-classification",
            model="Babelscape/wikineural-multilingual-ner",
            aggregation_strategy="simple"
        )
        
        # 3. Train Dialect Model natively from user dataset
        self.dialect_model = self._train_dialect_model()
        
        # Mappings
        self.topic_labels = ["Politics", "Sports", "Cinema", "Education", "Health", "Technology", "Agriculture", "Business"]
        self.toxic_labels = ["safe text", "offensive text"]
        
    def _train_dialect_model(self):
        print("Training pure Dialect model exclusively reading from new.json...")
        new_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'new.json')
        
        texts, labels = [], []
        
        # 1. Load Lexicons entirely from new.json
        self.lexicons = {"Telangana": set(), "Coastal": set(), "Rayalaseema": set()}
        if os.path.exists(new_path):
            with open(new_path, 'r', encoding='utf-8') as f:
                new_data = json.load(f)
            # Map into strict sets mapped to output classes
            if "telangana_slang_lexicon" in new_data:
                for cats in new_data["telangana_slang_lexicon"].values():
                    self.lexicons["Telangana"].update(cats)
                    texts.extend(cats)
                    labels.extend(["Telangana"] * len(cats))
            if "coastal_andhra_lexicon" in new_data:
                for cats in new_data["coastal_andhra_lexicon"].values():
                    self.lexicons["Coastal"].update(cats)
                    texts.extend(cats)
                    labels.extend(["Coastal"] * len(cats))
            if "rayalaseema_slang_lexicon" in new_data:
                for cats in new_data["rayalaseema_slang_lexicon"].values():
                    self.lexicons["Rayalaseema"].update(cats)
                    texts.extend(cats)
                    labels.extend(["Rayalaseema"] * len(cats))
        
        # 2. Advanced embedded ML model training (exclusively from new.json words)
        model = Pipeline([
            # Using character n-grams handles Telugu word suffixes perfectly!
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(3, 6), analyzer='char_wb')), 
            ('clf', LogisticRegression(random_state=42, max_iter=1000, class_weight="balanced"))
        ])
        
        if texts:
            model.fit(texts, labels)
            print(f"Dialect model augmented and trained EXCLUSIVELY on pure lexicon words from new.json!")
        return model
        
    def _predict_topic(self, text):
        out = self.zs_classifier(text, self.topic_labels)
        return out['labels'][0]
        
    def _predict_toxic(self, text):
        out = self.zs_classifier(text, self.toxic_labels)
        off_idx = out['labels'].index("offensive text")
        off_score = out['scores'][off_idx]
        
        # Dial up the threshold! Zero-shot is trigger happy. Require > 0.65 to be offensive.
        if off_score > 0.65:
            return {"label": "Offensive", "score": round(off_score, 3)}
        
        safe_idx = out['labels'].index("safe text")
        return {"label": "Safe", "score": round(out['scores'][safe_idx], 3)}
        
    def _predict_dialect(self, text):
        # 1. First Pass: Strict Lexicon checking for absolute precision
        score = {"Telangana": 0, "Coastal": 0, "Rayalaseema": 0}
        words = text.split()
        for word in words:
            for dialect, vocab in self.lexicons.items():
                if word in vocab:
                    score[dialect] += 2 # Heavy weight for exact dictionary matches
                    
        max_score = max(score.values())
        if max_score > 0:
            for dialect, val in score.items():
                if val == max_score:
                    return dialect
                    
        # 2. Second Pass: Fallback to probabilistic ML inference if no raw slang is hit
        pred = self.dialect_model.predict([text])[0] if self.dialect_model else "Coastal"
        # Standardize returns
        return "Coastal" if pred == "Coastal Andhra" else pred
        
    def _predict_ner(self, text):
        preds = self.ner_pipeline(text)
        entities = []
        for p in preds:
            if p['score'] > 0.6:
                mapped_entity = "PERSON" if p['entity_group'] == 'PER' else "LOCATION" if p['entity_group'] == 'LOC' else "ORGANIZATION" if p['entity_group'] == 'ORG' else p['entity_group']
                entities.append({"entity": mapped_entity, "word": p['word']})
        return entities

    def analyze(self, text: str):
        clean_text = normalize_telugu_text(text)
        
        if not clean_text:
            return {"error": "Empty text after preprocessing"}

        topic = self._predict_topic(clean_text)
        toxicity = self._predict_toxic(clean_text)
        dialect = self._predict_dialect(clean_text)
        ner = self._predict_ner(clean_text)
        
        return {
            "original_text": text,
            "clean_text": clean_text,
            "topic": topic,
            "toxicity": toxicity,
            "dialect": dialect,
            "entities": ner
        }

    def translate_dialect(self, text: str, target_dialect: str) -> str:
        # Standardized tuple map (Telangana, Coastal Andhra, Rayalaseema)
        mappings = [
            ("దవాఖానా", "ఆసుపత్రి", "వైద్యశాల"),
            ("అంగి", "చొక్కా", "షర్టు"),
            ("జాగా", "స్థలం", "తావు"),
            ("బువ్వ", "అన్నం", "కూడు"),
            ("పైసలు", "డబ్బులు", "రూపాయలు"),
            ("కిరాయి", "అద్దె", "బాడిగ"),
            ("బాయి", "నుయ్యి", "బావి"),
            ("గీడ", "ఇక్కడ", "ఈడ"),
            ("గాడ", "అక్కడ", "ఆడ"),
            ("ఏడ", "ఎక్కడ", "యాడ"),
            ("పోరడు", "అబ్బాయి", "పిల్లోడు"),
            ("పోరి", "అమ్మాయి", "పిల్ల"),
            ("మస్తు", "చాలా", "బాగా"),
            ("వస్తాం", "వస్తాము", "వస్తాండాం"),
            ("పోదాం", "వెళ్దాము", "పోదామప్ప"),
            ("సదువు", "చదువు", "విద్య"),
            ("బిస్తరు", "పరుపు", "చాప"),
            ("యెన్క", "వెనుక", "వెనక"),
            ("చెయ్యాలే", "చేయాలి", "చేయాల"),
            ("వత్తనరు", "వస్తున్నారు", "వస్తాండారు"),
            ("తిన్నవా", "తిన్నావా", "తిన్నావుండా"),
        ]
        
        target_indices = {
            "Telangana": 0,
            "Coastal": 1,
            "Coastal Andhra": 1,
            "Rayalaseema": 2
        }
        
        if target_dialect not in target_indices:
            return text
            
        target_idx = target_indices[target_dialect]
        translated = text
        
        for mapping in mappings:
            for i, word in enumerate(mapping):
                if i != target_idx:
                    # Replace word if found in text
                    translated = translated.replace(word, mapping[target_idx])
                    
        return translated

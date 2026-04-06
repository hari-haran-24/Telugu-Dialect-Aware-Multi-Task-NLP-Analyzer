import os
from datasets import load_dataset, Dataset
import pandas as pd

def load_topic_dataset():
    """
    Loads Telugu Topic Classification dataset.
    Prioritizes real Kaggle/IndicCorp subsets if available, falls back to simulated data.
    """
    try:
        # Assuming there is a standard telugu news dataset on huggingface Hub
        dataset = load_dataset("telugu_news", split="train")
        return dataset
    except Exception as e:
        print(f"Real Topic dataset not found/accessible ({e}). Simulating mapping of Telugu News categories...")
        # Simulated data of 8 classes: Politics, Sports, Cinema, Education, Health, Technology, Agriculture, Business
        data = {
            'text': [
                'ముఖ్యమంత్రి ఇవాళ అసెంబ్లీలో కీలక ప్రసంగం చేశారు లా అండ్ ఆర్డర్ పై సమీక్ష.',
                'భారత క్రికెట్ జట్టు సంచలన విజయం సాధించింది కోహ్లీ సెంచరీ.',
                'కొత్త సినిమా టీజర్ రిలీజ్ అయ్యింది దర్శకుడు రాజమౌళి కామెంట్స్.',
                'పాఠశాలల విద్యా విధానంలో మార్పులు తీసుకురావాలని విద్యా మంత్రిత్వ శాఖ నిర్ణయం.',
                'కరోనా వ్యాక్సినేషన్ ప్రక్రియ వేగవంతం, కొత్త ఆరోగ్య పథకాలు మంజూరు.',
                'కృత్రిమ మేధ (AI) సాంకేతికతతో కొత్త ఆవిష్కరణలు సాఫ్ట్‌వేర్ రంగంలో సంచలనం.',
                'రైతులకు కొత్త సబ్సిడీలు ఇస్తున్నట్లు ప్రభుత్వం తెలిపింది పంటల బీమా వర్తింపు.',
                'షేర్ మార్కెట్ భారీగా లాభాల్లో ముగిసింది, కొత్త కంపెనీల పెట్టుబడులు.'
            ],
            'label': [0, 1, 2, 3, 4, 5, 6, 7]
        }
        return Dataset.from_dict(data)

def load_toxic_dataset():
    """
    Loads HASOC/DravidianLangTech Telugu Toxic dataset.
    Binary classification: 0 for Safe, 1 for Offensive.
    """
    try:
        # Example loading from HASOC or DravidianLangTech (Simulated specific path)
        dataset = load_dataset("hasoc_2021", "te", split="train")
        return dataset
    except Exception as e:
        print(f"Real Toxic dataset not configured/accessible ({e}). Simulating HASOC Telugu...")
        data = {
            'text': [
                'ఈ వీడియో చాలా బాగుంది, మీకు శుభాకాంక్షలు.',
                'నీకు బుద్ధి జ్ఞానం లేదురా వెధవ, చెత్త కామెంట్స్ చేస్తున్నావు.',
                'చాలా అద్భుతమైన సమాచారం ఇచ్చారు కృతజ్ఞతలు.',
                'లఫూట్ గాడా, నీ ముఖం చూసుకో ముందు.'
            ],
            'label': [0, 1, 0, 1] 
        }
        return Dataset.from_dict(data)

def load_dialect_dataset():
    """
    Loads Custom Dialect Dataset.
    Classes: 0: Telangana, 1: Coastal Andhra, 2: Rayalaseema
    """
    print("Loading Custom Dialect Dataset...")
    data = {
        'text': [
            'మేము మార్కెట్ కి పోవుతాండ్లము, సాయంత్రం వస్తాము.', # Rayalaseema
            'మేము మార్కెట్ కి పోతున్నాము, సాయంత్రం వస్తాము.',     # Coastal Andhra
            'మనం మార్కెట్ కి పోతున్నం, సాయంత్రం వస్తం.'          # Telangana
        ],
        'label': [2, 1, 0]
    }
    return Dataset.from_dict(data)

def load_ner_dataset():
    """
    Loads AI4Bharat Naamapadam (IndicNER) for Telugu.
    """
    try:
        print("Attempting to load AI4Bharat/naamapadam te dataset...")
        dataset = load_dataset("ai4bharat/naamapadam", "te", split="train[:5%]")
        return dataset
    except Exception as e:
        print(f"Failed to load AI4Bharat Naamapadam ({e}). Simulating NER dataloader...")
        data = {
            'tokens': [
                ['హైదరాబాద్', 'లో', 'కెసిఆర్', 'గారు', 'మీటింగ్', 'ఏర్పాటు', 'చేశారు'],
                ['విరాట్', 'కోహ్లీ', 'భారతదేశం', 'కోసం', 'ఆడుతున్నాడు']
            ],
            'ner_tags': [
                [3, 0, 1, 0, 0, 0, 0], # 3: B-LOC, 1: B-PER, 0: O
                [1, 2, 3, 0, 0]        # 1: B-PER, 2: I-PER, 3: B-LOC, 0: O
            ]  
        }
        return Dataset.from_dict(data)

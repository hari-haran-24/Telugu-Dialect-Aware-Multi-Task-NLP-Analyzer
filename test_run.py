import sys
import os
sys.path.append(os.path.abspath("backend"))
from utils.inference import NLPAnalyzer

analyzer = NLPAnalyzer()
res = analyzer.analyze("ముఖ్యమంత్రి ఇవాళ అసెంబ్లీలో ప్రసంగించారు.")
print(res)

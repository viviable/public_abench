#!/usr/bin/env python3
"""SimpleQA final-evaluation entry point (OpenAI judge, seeded). See _simpleqa_eval.py."""
from _simpleqa_eval import main

if __name__ == "__main__":
    main(backend="openai")

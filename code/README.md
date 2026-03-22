# Cloned Repositories

## Repo 1: CK-PLUG
- **URL**: https://github.com/byronBBL/CK-PLUG
- **Purpose**: Controllable Knowledge Plug-in for fine-grained control of parametric vs. contextual knowledge reliance
- **Location**: `code/ck-plug/`
- **Key files**:
  - `ck.py` - Core CK-PLUG implementation with Confidence Gain metric
  - `eval_NQ.py` - Evaluation on Natural Questions
  - `eval_ConFiQA.py` - Evaluation on ConFiQA
  - `eval_MQuAKE.py` - Evaluation on MQuAKE
  - `eval_rag.py` - General RAG evaluation
- **Notes**: Implements the Confidence Gain (CG) metric that detects conflicts via entropy shifts. Critical for understanding when similarity eclipsing bypasses conflict detection.

## Repo 2: Context-Aware Decoding (CAD)
- **URL**: https://github.com/xhan77/context-aware-decoding
- **Purpose**: Contrastive decoding that amplifies difference between context-conditioned and unconditioned outputs
- **Location**: `code/context-aware-decoding/`
- **Notes**: Baseline method for controlling context influence. 319 citations.

## Repo 3: Knowledge Conflict (Wang et al., 2023)
- **URL**: https://github.com/yikee/Knowledge_Conflict
- **Purpose**: Framework for evaluating LLM knowledge conflict detection and resolution
- **Location**: `code/knowledge-conflict/`
- **Key files**:
  - `run.py` - Main execution script
  - `dataset/` - Dataset construction tools
  - `prompts/` - Prompt templates for conflict tasks
- **Notes**: Entity substitution and shuffling methods for creating conflicts. 9K entities across 20 domains.

## Repo 4: Knowledge Interplay (ECHOQA)
- **URL**: https://github.com/sitaocheng/Knowledge_Interplay
- **Purpose**: ECHOQA benchmark for studying interaction between parametric and contextual knowledge
- **Location**: `code/knowledge-interplay/`
- **Key files**:
  - `echoqa_dataset/` - Full dataset with Supportive/Complementary/Conflicting/Irrelevant categories
  - `src/` - Source code for experiments
  - `prompt/` - Prompt templates
- **Notes**: **Primary resource** - ECHOQA's "Complementary" category directly tests the similarity eclipsing scenario. Data includes per-model parametric memories.

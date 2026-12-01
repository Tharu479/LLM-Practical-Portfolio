# Lab 4: Fine-Tuning an LLM using LoRA

## Objective
Fine-tune a small instruction-tuned language model on a custom computer shop dataset using LoRA, and compare it with the original model.

## Tools
Python, Google Colab (GPU), Transformers, Datasets, PEFT, TRL, Accelerate, bitsandbytes

- **Available GPU:** Tesla T4 (memory as shown in the screenshot)
- **Why a GPU is useful:** it performs many computations in parallel, which greatly reduces the time needed to fine-tune a language model.

## Model
`HuggingFaceTB/SmolLM2-360M-Instruct`, a small instruction-tuned causal language model suited to limited GPU resources.

## Dataset
30 question-and-answer pairs about a fictional shop, TechZone Computer Shop (`computer_shop_dataset.json`).

Format: `Question: ...` followed by `Answer: ...`

## LoRA Configuration
| Setting | Value |
|---|---|
| r | 8 |
| lora_alpha | 16 |
| lora_dropout | 0.1 |
| bias | none |
| task_type | CAUSAL_LM |

QLoRA (4-bit) was not used.

## Training
Trained with TRL's `SFTTrainer`: 15 epochs, batch size 2, learning rate 2e-4.

## Results
The same five questions were asked to both models: two from the dataset and three not in it.

### Comparison
| Question | In dataset? | Original model | Fine-tuned model |
|---|---|---|---|
| Do you sell gaming laptops? | Yes | Says it is an AI assistant | Correct brands |
| Can I order products online? | Yes | Says it cannot order products | Correct, but omits the website |
| Is the shop open on Saturday? | No | Says it has no schedule information | Correct, awkwardly worded |
| Can you fix a broken laptop screen? | No | Says it cannot fix devices | Plausible, but screen repair is not specifically in the dataset |
| Do you sell computer monitors? | No | Says it is an AI assistant | Unsupported: monitors are not in the dataset |

After fine-tuning, the model answered as the shop, while the original answered as a general AI assistant. However, the fine-tuned model also stated that the shop sells monitors from particular brands, which the dataset never says. This is an example of hallucination: fine-tuning on a small dataset does not guarantee factual answers.

**Prompt formats:** the original model was prompted with its built-in chat format and the fine-tuned model with the Question/Answer format used in training. The questions were the same.

## Limitations
- The dataset is very small
- Only five test questions, judged by reading the answers
- The model may give confident but wrong answers about things not in the dataset


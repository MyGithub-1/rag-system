from transformers import BartForConditionalGeneration, BartTokenizer
import torch

# Load BART model and tokenizer
tokenizer = BartTokenizer.from_pretrained("facebook/bart-large")
model = BartForConditionalGeneration.from_pretrained("facebook/bart-large")

# adapt to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Function to generate response using BART
def reformulate_query(query, n=2):
    inputs = tokenizer(query, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs, # Pass the input tensors to the model
        num_return_sequences=n,
        max_length=64, # Max length of the generated sequence
        num_beams=10, 
        # 值越大：探索越充分 → 输出更好但更慢
        # num_beams=1 时等于 greedy search
        # 通常选 3~5 在质量和速度之间最佳
        # 和 do_sample=True 一起使用时，可产生更丰富多样的输出
        temperature=1.5, # High temperature for more diverse outputs
        top_k=50, # Consider top 50 tokens
        do_sample=True, # Enable sampling
    )
    # Decode the outputs one by one
    reformulations = [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
    all_queries = [query] + reformulations
    return all_queries

# Generate reformulations from an example query
query_old = "How do transformer-based systems process natural language?"
query = "基于Transformer的系统如何处理自然语言？"
reformulated_queries = reformulate_query(query)
print(f"Original Query: {query}")
print("Reformulated Queries: ")
for i, q in enumerate(reformulated_queries[1:], 1):
    print(f"{i}. {q}")


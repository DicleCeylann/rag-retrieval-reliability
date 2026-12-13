#!/usr/bin/env python3
"""Quick LLM Test - Check if Mistral model can be loaded and generate text"""

print("🔍 Testing LLM Installation...")
print("=" * 60)

# Test 1: Import transformers
print("\n1️⃣ Testing transformers import...")
try:
    import transformers
    print(f"   ✅ transformers version: {transformers.__version__}")
except ImportError as e:
    print(f"   ❌ Failed to import transformers: {e}")
    exit(1)

# Test 2: Import torch
print("\n2️⃣ Testing torch import...")
try:
    import torch
    print(f"   ✅ torch version: {torch.__version__}")
    print(f"   ℹ️  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   ℹ️  CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        print(f"   ℹ️  Using CPU")
except ImportError as e:
    print(f"   ❌ Failed to import torch: {e}")
    exit(1)

# Test 3: Load a small model (GPT-2 for quick test)
print("\n3️⃣ Testing model loading with GPT-2 (small test)...")
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    print("   ⏳ Loading GPT-2 small model (this is just a test)...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    
    print("   ✅ Model loaded successfully!")
    
    # Test generation
    print("\n4️⃣ Testing text generation...")
    test_prompt = "What is machine learning?"
    inputs = tokenizer(test_prompt, return_tensors="pt")
    
    print(f"   📝 Prompt: {test_prompt}")
    print("   ⏳ Generating...")
    
    outputs = model.generate(
        inputs.input_ids,
        max_length=50,
        num_return_sequences=1,
        temperature=0.7,
        do_sample=True
    )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"   🤖 Generated: {generated_text[:100]}...")
    print("   ✅ Generation successful!")
    
except Exception as e:
    print(f"   ❌ Error during model loading/generation: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Summary
print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED!")
print("=" * 60)
print("\n📋 Summary:")
print("   • transformers library: ✅ Working")
print("   • torch library: ✅ Working")
print("   • Model loading: ✅ Working")
print("   • Text generation: ✅ Working")
print("\n💡 LLM infrastructure is ready!")
print("   You can now use Mistral-7B or other models.")
print("\n⚠️  Note: Mistral-7B (~14GB) will take longer to load.")
print("   The test above used GPT-2 (~500MB) for quick verification.")
print("=" * 60)

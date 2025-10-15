"""
Test script for the Dataset Compilation Agent
"""

import asyncio
import os

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import the agent
from dataset_agent import DatasetAgent


async def test_basic_functionality():
    """Test basic agent functionality with a simple query"""

    # Get API keys
    openai_key = os.getenv("OPENAI_API_KEY")
    serper_key = os.getenv("SERPER_API_KEY")

    if not serper_key:
        print("⚠️  Warning: SERPER_API_KEY not found in environment")
        print("Please set SERPER_API_KEY")
        return

    # Simple test query
    test_query = "Find the top 3 most valuable tech companies by market cap and their CEOs"

    print("🚀 Starting Dataset Compilation Agent Test")
    print(f"📝 Query: {test_query}")
    print("-" * 50)

    try:
        async with DatasetAgent(
                openai_key,
                serper_key,
                default_model="gpt-4.1-mini",
                planning_model="gpt-4.1-mini",
                final_model="gpt-4.1-mini",
                output_dir="output/test_agent"
        ) as agent:
            result = await agent.compile_dataset(test_query)

            print("\n✅ Test completed successfully!")
            print("-" * 50)
            print(f"📊 Results Summary:")
            print(f"  - Entities found: {result['metadata']['total_entities']}")
            print(f"  - Iterations used: {result['metadata']['iterations']}")
            print(f"  - Total cost: {result['metadata']['cost_tracking']['total_cost']}")
            print(f"  - Runtime: {result['metadata']['cost_tracking']['runtime_seconds']:.2f}s")

            print("\n📋 Sample Data (first 2 entities):")
            for i, entity in enumerate(result['data'][:2], 1):
                print(f"\n  Entity {i}:")
                for key, value in entity.items():
                    print(f"    {key}: {value}")

            print(f"\n💾 Full results saved to: output/test_agent/output.json")

    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        print("\nPlease check:")
        print("1. API keys are correctly set")
        print("2. You have credits/quota for all APIs")
        print("3. Internet connection is stable")


async def test_tools_only():
    """Test individual tools without full agent flow"""

    print("🔧 Testing Individual Tools")
    print("-" * 50)

    from dataset_agent import Tools

    serper_key = os.getenv("SERPER_API_KEY")

    if not serper_key:
        print("⚠️  Skipping tool tests - SERPER_API_KEY not found")
        return

    async with Tools(serper_key) as tools:
        # Test search
        print("\n1. Testing Search Tool...")
        try:
            results = await tools.search(["OpenAI GPT-5 release date"])
            if results and not results[0].get("error"):
                print("   ✅ Search tool working")
                print(f"   Found {len(results[0].get('organic', []))} results")
            else:
                print(f"   ⚠️ Search returned: {results[0].get('error', 'Unknown error')}")
        except Exception as e:
            print(f"   ❌ Search failed: {e}")

        # Test read
        print("\n2. Testing Read Tool...")
        try:
            results = await tools.read([
                ("https://en.wikipedia.org/wiki/Main_Page", "What is the purpose of Wikipedia?")
            ])
            if results and not results[0].get("error"):
                print("   ✅ Read tool working")
                print(f"   Extracted: {str(results[0]['content'])[:100]}...")
            else:
                print(f"   ⚠️ Read returned: {results[0].get('error', 'Unknown error')}")
        except Exception as e:
            print(f"   ❌ Read failed: {e}")


async def main():
    """Run all tests"""

    print("=" * 60)
    print("DATASET COMPILATION AGENT - TEST SUITE")
    print("=" * 60)

    # Test tools first (lower cost)
    await test_tools_only()

    print("\n" + "=" * 60)

    # Ask before running full test
    response = input("\n🤔 Run full agent test? This will use API credits (y/n): ")
    if response.lower() == 'y':
        await test_basic_functionality()
    else:
        print("Skipping full agent test")

    print("\n" + "=" * 60)
    print("TEST SUITE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())

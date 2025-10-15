"""
Dataset Compilation Agent System
An LLM-based agent that compiles datasets from the internet based on user queries.
"""

import argparse
import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

import tiktoken
from dotenv import load_dotenv
from openai import AsyncOpenAI

from tools import Tools, tools_spec

# Load environment variables
load_dotenv()

# Suppress ScrapeGraphAI verbose logging
logging.getLogger('web-loader').setLevel(logging.WARNING)
logging.getLogger('scrapegraphai').setLevel(logging.WARNING)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration from environment
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

# Cost tracking (prices per 1K tokens - adjust based on actual GPT-5 pricing)
PRICING = {
    "gpt-4.1": {"input": 3.0 / 1000, "output": 12.0 / 1000},
    "gpt-4.1-mini": {"input": 0.8 / 1000, "output": 3.2 / 1000},
    "gpt-5": {"input": 1.25 / 1000, "output": 10. / 1000},
    "gpt-5-mini": {"input": 0.25 / 1000, "output": 2.0 / 1000}
}


@dataclass
class CostTracker:
    """Track API usage and costs"""
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost: float = 0.0
    api_calls: int = 0
    start_time: float = field(default_factory=time.time)

    def add_usage(self, model: str, input_tokens: int, output_tokens: int):
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.api_calls += 1

        if model in PRICING:
            cost = (input_tokens * PRICING[model]["input"] +
                    output_tokens * PRICING[model]["output"]) / 1000
            self.total_cost += cost

    def get_summary(self) -> Dict[str, Any]:
        return {
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost": f"${self.total_cost:.4f}",
            "api_calls": self.api_calls,
            "runtime_seconds": time.time() - self.start_time
        }


class DatasetAgent:
    """Main agent class for dataset compilation"""

    def __init__(self, openai_key: str, serper_key: str,
                 default_model: str = "gpt-4.1-mini", planning_model: str = "gpt-4.1",
                 final_model: str = "gpt-4.1", max_iterations: int = 5,
                 max_retries: int = 3, retry_delay: int = 2, output_dir: str = "output",
                 scrapegraphai: bool = False):
        self.client = AsyncOpenAI(api_key=openai_key)
        self.tools = None
        self.serper_key = serper_key
        self.scrapegraphai = scrapegraphai

        # Model configuration
        self.default_model = default_model
        self.planning_model = planning_model
        self.final_model = final_model
        self.max_iterations = max_iterations
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Output directory for streaming results
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.logs_file = os.path.join(self.output_dir, "logs.jsonl")
        self.results_file = os.path.join(self.output_dir, "results.jsonl")
        self.output_file = os.path.join(self.output_dir, "output.json")

        # State management
        self.user_query = ""
        self.plan = ""
        self.logs = []
        self.results = []
        self.iteration = 0
        self.cost_tracker = CostTracker()

    async def __aenter__(self):
        self.tools = await Tools(
            self.serper_key,
            self.max_retries, self.retry_delay
        ).__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.tools:
            await self.tools.__aexit__(exc_type, exc_val, exc_tb)

    def _write_log(self, log_entry: str):
        """Write a log entry to the JSONL file"""
        with open(self.logs_file, "a") as f:
            f.write(json.dumps({"timestamp": datetime.now().isoformat(), "log": log_entry}) + "\n")

    def _write_result(self, result: Any):
        """Write a result entry to the JSONL file"""
        with open(self.results_file, "a") as f:
            f.write(json.dumps(
                {
                    "timestamp": datetime.now().isoformat(),
                    "result": result
                }) + "\n")

    def _count_tokens(self, text: str, model: str = None) -> int:
        """Estimate token count for a text"""
        if model is None:
            model = self.default_model
        try:
            encoding = tiktoken.encoding_for_model(model)
        except:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

    async def _call_llm(self, messages: List[Dict[str, str]], model: str = None,
                        tools_spec: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """Call OpenAI API with error handling and cost tracking"""
        if model is None:
            model = self.default_model

        # Estimate input tokens
        input_text = " ".join([m["content"] for m in messages if "content" in m])
        input_tokens = self._count_tokens(input_text, model)

        for attempt in range(self.max_retries):
            try:
                kwargs = {"model": model, "messages": messages}
                if tools_spec:
                    kwargs["tools"] = tools_spec
                    kwargs["tool_choice"] = "auto"

                response = await self.client.chat.completions.create(**kwargs)

                # Track usage
                output_tokens = response.usage.completion_tokens if response.usage else 100
                self.cost_tracker.add_usage(model, input_tokens, output_tokens)

                return response

            except Exception as e:
                logger.error(f"LLM call failed (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
                else:
                    raise

    async def do_planning(self, query: str) -> str:
        """Create initial plan for dataset compilation"""
        self.user_query = query

        planning_prompt = f"""You are a planning agent for dataset compilation.

### User Query:
{query}

### Today's Date:
{datetime.now().strftime('%Y-%m-%d')}

### Instructions:
Your task is to create a comprehensive plan for gathering this dataset from the internet.

Please provide:
1. A step-by-step strategy for finding and compiling this information
2. Key search queries and information sources to explore
3. The expected output format as a JSON schema (list of dictionaries with specific fields)
4. Potential challenges and how to address them
5. Success criteria for the dataset

Be specific and thorough in your planning. This plan will guide the execution phase."""

        messages = [
            {"role": "system", "content": "You are an expert data collection strategist."},
            {"role": "user", "content": planning_prompt}
        ]

        logger.info(f"Starting planning phase with {self.planning_model}")
        response = await self._call_llm(messages, model=self.planning_model)
        self.plan = response.choices[0].message.content

        logger.info(f"Planning complete for query: {query[:100]}...")
        logger.info(f"Plan summary: {self.plan}...")

        # save plan to plan.txt
        with open(os.path.join(self.output_dir, "plan.txt"), "w") as f:
            f.write(self.plan)

        return self.plan

    async def execute_tools(self, tool_calls) -> List[Dict[str, Any]]:
        """Execute tool calls and return results"""
        results = []

        # Group tool calls by type for batch processing
        searches = []
        reads = []

        for call in tool_calls:
            func_name = call.function.name
            args = json.loads(call.function.arguments)

            if func_name == "search":
                searches.extend(args.get("queries", []))
            elif func_name == "read":
                urls_prompts = [(item["url"], item["prompt"])
                                for item in args.get("urls_with_prompts", [])]
                reads.extend(urls_prompts)
            elif func_name == "log":
                note = args.get("note", "")
                if note:
                    log_entry = f"[{datetime.now().strftime('%H:%M:%S')}] {note}"
                    self.logs.append(log_entry)
                    self._write_log(log_entry)
                    logger.info(f"💭 AGENT LOG: {note}")
                    results.append({"tool": "log", "status": "logged"})
                else:
                    logger.warning("⚠️ log called with empty note")
                    results.append({"tool": "log", "status": "failed", "reason": "empty note"})
            elif func_name == "add_result":
                entity = args.get("entity", "")
                entity = json.loads(entity) if isinstance(entity, str) else entity
                if entity:
                    self.results.append(entity)
                    self._write_result(entity)
                    logger.info(f"✅ RESULT ADDED: {json.dumps(entity, indent=2)[:300]}...")
                    results.append({"tool": "add_result", "status": "added", "entity": entity})
                else:
                    logger.warning("⚠️ add_result called with empty entity")
                    results.append({"tool": "add_result", "status": "failed", "reason": "empty entity"})
            elif func_name == "finish":
                summary = args.get("summary", "")
                if summary:
                    logger.info(f"🏁 FINISH: {summary}")
                    results.append({"tool": "finish", "status": "complete", "summary": summary})
                else:
                    logger.warning("⚠️ finish called with empty summary")
                    results.append({"tool": "finish", "status": "failed", "reason": "empty summary"})
        # Execute batch operations
        if searches:
            search_results = await self.tools.search(searches)
            for query, result in zip(searches, search_results):
                results.append({"tool": "search", "query": query, "result": result})

        if reads:
            read_results = await self.tools.read(reads, scrapegraphai=self.scrapegraphai)
            for (url, prompt), result in zip(reads, read_results):
                results.append({"tool": "read", "url": url, "prompt": prompt, "result": result})

        return results

    async def run_iteration(self, previous_outcome: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
        """Run a single iteration of the agent loop"""
        self.iteration += 1
        logger.info(f"📍 Starting iteration {self.iteration}/{self.max_iterations}")

        # Prepare context
        context = f"""You are a dataset compilation agent. Your task is to gather information to build a dataset based on the user's query.

### User Query:
{self.user_query}

### Today's Date:
{datetime.now().strftime('%Y-%m-%d')}

### Plan:
{self.plan}

### Execution Log (last 25 entries):
{chr(10).join(self.logs[-25:])}

### Current Results (total {len(self.results)} entities, but might contain duplicates or incomplete data):
{self.results}

### Previous Step Outcome:
{json.dumps(previous_outcome, indent=2)[:3000]}  # Truncate for context

### Iteration: {self.iteration}/{self.max_iterations}

### Further instructions:
Think step by step:
1. Analyze the previous results
2. Determine what information is still needed
3. Decide on the next actions to take
4. Use multiple tools in parallel, do everything in parallel that is not dependent on each other (e.g. make a not about previous results but at the same time make the next searches and add results that you have found already)
5. Add results as you find valid entities
6. Call 'finish' when the dataset is complete or no more progress can be made, so always check the current results if they satisfy the user prompt

Remember to:
- Log important findings and strategy updates
- Add valid entities to results as you find them
- Summarize long responses in logs to save context
- Work efficiently to minimize costs"""

        messages = [
            {"role": "system", "content": "You are an expert data collection agent."},
            {"role": "user", "content": context}
        ]

        response = await self._call_llm(messages, model=self.default_model, tools_spec=tools_spec)

        # Check for tool calls
        message = response.choices[0].message
        if message.tool_calls:
            logger.info(f"🔧 Executing {len(message.tool_calls)} tool calls")
            outcome = await self.execute_tools(message.tool_calls)

            # Check if finish was called
            finished = any(r.get("tool") == "finish" for r in outcome)
            return outcome, finished
        else:
            # No tool calls, agent is thinking
            if message.content:
                thinking = message.content[:500]
                log_entry = f"[{datetime.now().strftime('%H:%M:%S')}] Thinking: {thinking}"
                self.logs.append(log_entry)
                self._write_log(log_entry)
                logger.info(f"🤔 AGENT THINKING: {thinking}")
            return [], False

    async def format_final_output(self) -> List[Dict[str, Any]]:
        """Use LLM to format final output according to plan"""
        logger.info(f"📝 Formatting final output with {self.final_model}")

        formatting_prompt = f"""You are formatting the final dataset output.

### Original user query:
{self.user_query}

### Plan (including output format):
{self.plan}

### Collected Results:
{json.dumps(self.results, indent=2)}

### Execution Log Summary (last 20 entries):
{chr(10).join(self.logs[-20:])}

### Instructions:
Please create the final dataset output:
1. Follow the output format specified in the plan
2. Clean and standardize the data
3. Remove duplicates
4. Ensure all required fields are present
5. Sort appropriately

Return ONLY a valid JSON with the data in this form:""" + r"""
{
    "data": [ ... ]  # List of result dictionaries with the specified fields
}
"""

        messages = [
            {"role": "system", "content": "You are a data formatting expert."},
            {"role": "user", "content": formatting_prompt}
        ]

        response = await self._call_llm(messages, model=self.final_model)

        try:
            res_string = response.choices[0].message.content

            if "```json" in res_string:
                res_string = res_string.replace("```json", "").replace("```", "").strip()

            final_data_all = json.loads(res_string)
            final_data = final_data_all.get("data")
            if not isinstance(final_data, list):
                logger.error("Final output 'data' is not a list")
                return self.results
            return final_data
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse final output as JSON: {e}")
            return self.results

    async def compile_dataset(self, query: str) -> Dict[str, Any]:
        """Main entry point for dataset compilation"""
        logger.info(f"🚀 Starting dataset compilation")
        logger.info(f"📋 Query: {query}")
        logger.info(f"🤖 Models: default={self.default_model}, planning={self.planning_model}, final={self.final_model}")

        # Save user prompt to prompt.txt in output dir
        with open(os.path.join(self.output_dir, "prompt.txt"), "w") as f:
            f.write(query)

        # Planning phase
        await self.do_planning(query)

        # Execution loop
        previous_outcome = []
        finished = False

        while self.iteration < self.max_iterations and not finished:
            previous_outcome, finished = await self.run_iteration(previous_outcome)

            if not previous_outcome and not finished:
                logger.warning("⚠️ No actions taken in iteration")
                self.logs.append("No actions taken - considering completion")
                break

        # Format final output
        logger.info("🎯 Formatting final output...")
        final_data = await self.format_final_output()

        # Save output
        output = {
            "query": self.user_query,
            "data": final_data,
            "metadata": {
                "total_entities": len(final_data),
                "iterations": self.iteration,
                "cost_tracking": self.cost_tracker.get_summary(),
                "models_used": {
                    "default": self.default_model,
                    "planning": self.planning_model,
                    "final": self.final_model
                },
                "timestamp": datetime.now().isoformat()
            }
        }

        logger.info(f"✅ Dataset compilation complete. {len(final_data)} entities found.")
        logger.info(f"💰 Cost summary: {self.cost_tracker.get_summary()}")

        with open(self.output_file, "w") as f:
            json.dump(output, f, indent=2)

        return output


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Dataset Compilation Agent')

    # Query argument
    parser.add_argument('query', nargs='?',
                        default="Find the CEOs of all companies in the S&P 500 whose share price is above $2,000",
                        help='Query for dataset compilation')

    # Model configuration
    parser.add_argument('--default-model', default='gpt-4.1-mini',
                        help='Default model for execution (default: gpt-4.1-mini)')
    parser.add_argument('--planning-model', default='gpt-4.1',
                        help='Model for planning phase (default: gpt-4.1)')
    parser.add_argument('--final-model', default='gpt-4.1',
                        help='Model for final formatting (default: gpt-4.1)')
    parser.add_argument('--scrapegraphai', action='store_true',
                        help='Use ScrapeGraphAI for web scraping (default: False)')

    # Execution parameters
    parser.add_argument('--max-iterations', type=int, default=20,
                        help='Maximum iterations (default: 20)')
    parser.add_argument('--max-retries', type=int, default=3,
                        help='Maximum API retries (default: 3)')
    parser.add_argument('--retry-delay', type=int, default=2,
                        help='Retry delay in seconds (default: 2)')

    # Logging
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug logging')

    return parser.parse_args()


async def main():
    """Main research agent
    example_queries = [
        "Find the CEOs of all companies in the S&P 500 whose share price is above $2,000",
        "Find the input and output token costs of all thinking models that are available via an API",
        "Find actions taken by US presidents that have affected press freedom in the US"
    ]
    """
    args = parse_arguments()

    # Configure logging level
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join("output", timestamp)

    # Log configuration
    logger.info("=" * 60)
    logger.info("DATASET COMPILATION AGENT")
    logger.info("=" * 60)
    logger.info(f"Configuration:")
    logger.info(f"  Models: default={args.default_model}, planning={args.planning_model}, final={args.final_model}")
    logger.info(f"  Max iterations: {args.max_iterations}")
    logger.info(f"  Max retries: {args.max_retries}")
    logger.info(f"  Retry delay: {args.retry_delay}s")
    logger.info("=" * 60)
    logger.info(f"Use scrapegraphai: {args.scrapegraphai}")
    logger.info(f"Output directory: {output_dir}")

    # Run the agent
    async with DatasetAgent(
            OPENAI_API_KEY,
            SERPER_API_KEY,
            default_model=args.default_model,
            planning_model=args.planning_model,
            final_model=args.final_model,
            max_iterations=args.max_iterations,
            max_retries=args.max_retries,
            retry_delay=args.retry_delay,
            output_dir=output_dir,
            scrapegraphai=args.scrapegraphai
    ) as agent:
        result = await agent.compile_dataset(args.query)

        print("\n" + "=" * 50)
        print("COMPILATION COMPLETE")
        print("=" * 50)
        print(f"Query: {args.query}")
        print(f"Entities found: {result['metadata']['total_entities']}")
        print(f"Total cost: {result['metadata']['cost_tracking']['total_cost']}")
        print(f"Runtime: {result['metadata']['cost_tracking']['runtime_seconds']:.2f} seconds")
        print(f"Output saved to: output.json")


if __name__ == "__main__":
    asyncio.run(main())

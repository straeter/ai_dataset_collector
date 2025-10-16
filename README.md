# Dataset Compilation Agent

An intelligent LLM-based agent system that compiles datasets from the internet based on user queries.

<img src="static/collector_preview.png" alt="Alt text" width="500"/>

## 🚀 Quick Start with Streamlit App (Recommended)

The easiest way to use the agent is through the **Streamlit web interface**:

```bash
streamlit run app.py
```

This launches an interactive web application where you can:

- **Configure queries and parameters** in an intuitive sidebar interface
- **Monitor real-time execution** with live logs and agent reasoning
- **View results as they're collected** with automatic updates
- **Track costs and performance** including token usage, API calls, and runtime
- **Download complete datasets** in JSON format with metadata
- **Load and review previous runs** from the output history
- **Adjust agent settings** (models, max iterations, scraping method) without code changes

Each run creates a timestamped folder in `output/` containing:
- `logs.jsonl` - Detailed execution logs
- `results.jsonl` - Collected results as they're added
- `output.json` - Final formatted dataset with metadata

The Streamlit app provides the best user experience with visual feedback, real-time monitoring, and easy parameter tuning.

## Features

- **Autonomous Planning**: GPT-4.1 powered planning phase to strategize data collection
- **Dual Scraping Methods**: ScrapeGraphAI for dynamic websites (optional) with BeautifulSoup+GPT fallback/alternative
- **Parallel Tool Execution**: Async implementation for efficient parallel searches and web scraping
- **Cost Tracking**: Monitors token usage and API costs in real-time
- **Interactive Web Interface**: Streamlit app for easy configuration and monitoring
- **Error Handling**: Robust retry logic and automatic fallback mechanisms
- **Flexible Output**: Automatically formats results according to the query requirements
- **Verbose Logging**: Detailed logging of all tool use and agent reasoning

## Architecture

```
User Query → Planning Agent (GPT-4.1) → Execution Loop (GPT-4.1-mini) → Final Formatting (GPT-4.1) → Output
                                                  ↓
                                         Tools (Search, Read, Log, Add Result)
```

## Setup

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Set up API keys**:

Create a `.env` file in the project directory:
```env
OPENAI_API_KEY=your_openai_api_key_here
SERPER_API_KEY=your_serper_api_key_here
SCRAPEGRAPHAI_API_KEY=your_scrapegraphai_api_key_here  # Optional
```

Or set them as environment variables:
```bash
export OPENAI_API_KEY="your_key"
export SERPER_API_KEY="your_key"
export SCRAPEGRAPHAI_API_KEY="your_key"  # Optional
```

3. **Get API Keys**:
   - **OpenAI**: From https://platform.openai.com (required)
   - **Serper**: Free tier at https://serper.dev (required)
   - **ScrapeGraphAI**: From https://scrapegraphai.com (optional, for advanced web scraping)

4. **Run the app**:
```bash
streamlit run app.py
```

## Usage

### Streamlit Web Interface (Recommended)

Launch the interactive web application:

```bash
streamlit run app.py
```

**Key Features:**
- Real-time log streaming as the agent runs
- Live cost tracking and performance metrics
- Easy parameter configuration via sidebar
- View and download results instantly
- Load previous runs from output history
- No coding required - just enter your query and click "Run Agent"

**Example Workflow:**
1. Enter your query (e.g., "Find the top 10 AI startups with over $100M in funding")
2. Adjust settings in sidebar (model selection, max iterations, scraping method)
3. Click "Run Agent"
4. Watch logs and results populate in real-time
5. Download final dataset with metadata when complete

### Command Line Interface

For programmatic usage or automation:

```bash
python dataset_agent.py "Your query here"
```

With custom models and parameters:
```bash
python dataset_agent.py "Find top AI companies" \
    --default-model gpt-4.1-mini \
    --planning-model gpt-4.1 \
    --final-model gpt-4.1 \
    --max-iterations 20 \
    --max-retries 5 \
    --retry-delay 3 \
    --debug \
    --scrapegraphai  # Include this flag to enable ScrapeGraphAI
```

All available arguments:
```
positional arguments:
  query                 Query for dataset compilation

optional arguments:
  --default-model       Default model for execution (default: gpt-4.1-mini)
  --planning-model      Model for planning phase (default: gpt-4.1)
  --final-model         Model for final formatting (default: gpt-4.1)
  --max-iterations      Maximum iterations (default: 5)
  --max-retries         Maximum API retries (default: 3)
  --retry-delay         Retry delay in seconds (default: 2)
  --debug               Enable debug logging
  --scrapegraphai       Enable ScrapeGraphAI for web scraping
```

### Python API

For integration into your own applications:

```python
import asyncio
from dataset_agent import DatasetAgent

async def run():
    query = "Find the CEOs of all companies in the S&P 500 whose share price is above $2,000"

    async with DatasetAgent(
        OPENAI_API_KEY,
        SERPER_API_KEY,
        default_model="gpt-4.1-mini",
        planning_model="gpt-4.1",
        final_model="gpt-4.1",
        max_iterations=20,
        scrapegraphai=False  # Set to True if you want to use ScrapeGraphAI
    ) as agent:
        result = await agent.compile_dataset(query)
        print(f"Found {len(result['data'])} entities")

asyncio.run(run())
```

### Example Queries

1. **Corporate Data**:
   ```
   "Find the CEOs of all companies in the S&P 500 whose share price is above $2,000"
   ```

2. **AI Model Pricing**:
   ```
   "Find the input and output token costs of all thinking models that are available via an API"
   ```

3. **Historical Analysis**:
   ```
   "Find actions taken by US presidents that have affected press freedom in the US"
   ```

## Models Configuration

The system defaults to using GPT-5 models (October 2025):
- **Default Model**: `gpt-4.1-mini` (execution loop)
- **Planning Model**: `gpt-4.1` (initial planning)
- **Final Model**: `gpt-4.1` (output formatting)

For testing with current models (pre-GPT-5), you can override with:
```bash
python dataset_agent.py "Your query" \
    --default-model gpt-4.1-mini \
    --planning-model gpt-4.1 \
    --final-model gpt-4.1
```

## Output Format

The agent saves results to `output.json`:

```json
{
  "query": "original user query",
  "data": [
    {
      "field1": "value1",
      "field2": "value2",
      ...
    }
  ],
  "metadata": {
    "total_entities": 10,
    "iterations": 5,
    "cost_tracking": {
      "total_input_tokens": 5000,
      "total_output_tokens": 2000,
      "total_cost": "$0.0850",
      "api_calls": 15,
      "runtime_seconds": 45.2
    },
    "models_used": {
      "default": "gpt-5-mini",
      "planning": "gpt-5",
      "final": "gpt-5"
    },
    "timestamp": "2025-10-10T14:30:00"
  }
}
```

## Agent Workflow

1. **Planning Phase** (`do_planning` method):
   - Analyzes the query
   - Develops search strategy
   - Defines output schema
   - Identifies potential challenges

2. **Execution Loop** (up to 20 iterations):
   - Thinks about current state
   - Executes tools in parallel
   - Logs findings and reasoning
   - Adds valid results
   - Decides next actions

3. **Final Formatting**:
   - Cleans and standardizes data
   - Removes duplicates
   - Ensures schema compliance
   - Sorts appropriately

## Tools Available

- **search**: Web search via Serper API (batched execution)
- **read**: Extract information from URLs
  - Optional: ScrapeGraphAI for intelligent extraction + dynamic websites (takes longer)
  - Fallback: BeautifulSoup + GPT-4o-mini for when ScrapeGraphAI fails / not enabled
- **log**: Add notes to execution log (visible in console)
- **add_result**: Add entities to dataset
- **finish**: Complete the compilation

## Performance Optimization

- Parallel tool execution using asyncio
- Batch processing for multiple searches/reads
- Token counting for cost estimation
- Context management to stay within limits
- Automatic retries with exponential backoff
- **Dual scraping strategy**: ScrapeGraphAI optional, BeautifulSoup fallback for 403s

## Error Handling

- Automatic retry (3 attempts) for failed API calls
- Rate limit handling with backoff
- **403 Handling**: Automatic fallback to BeautifulSoup with rotating user agents
- Graceful degradation on tool failures
- Comprehensive error logging

## Cost Management

The system tracks:
- Total input/output tokens
- API call count
- Estimated costs (based on model pricing)
- Runtime duration

## Logging

Detailed logging includes:
- 🚀 Startup configuration
- 📍 Iteration markers
- 🔧 Tool execution details with arguments
- 💭 Agent reasoning and notes
- ✅ Found entities
- 🤔 Agent thinking process
- ⚠️ Warnings and fallbacks
- 🏁 Completion status

To suppress ScrapeGraphAI verbose output, the system automatically sets its logging to WARNING level.

## Limitations

- Maximum 20 iterations per query
- Context window constraints
- API rate limits
- Cost considerations for large datasets

## Development

To extend the agent:

1. **Add new tools**: Update `Tools` class and `_get_tools_spec()`
2. **Modify planning**: Adjust `do_planning()` method and planning prompt
3. **Change models**: Pass different model names as arguments
4. **Adjust costs**: Update `PRICING` dictionary
5. **Customize scraping**: Modify `read_with_scrapegraphai()` or `read_with_beautifulsoup()`

## Troubleshooting

- **Rate limits**: Increase `RETRY_DELAY` and batch sizes
- **Token limits**: Reduce context in prompts
- **API errors**: Check API keys and quotas
- **Output issues**: Review planning phase output format
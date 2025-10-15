"""
Streamlit App for Dataset Agent
Provides a web interface to run the dataset agent and monitor progress in real-time.
"""

import asyncio
import json
import os
import streamlit as st
import time
from datetime import datetime
import pandas as pd
from dotenv import load_dotenv

from dataset_agent import DatasetAgent

# Load environment variables
load_dotenv()

# Page config
st.set_page_config(
    page_title="Dataset Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "agent_running" not in st.session_state:
    st.session_state.agent_running = False
if "output_dir" not in st.session_state:
    st.session_state.output_dir = None
if "run_task" not in st.session_state:
    st.session_state.run_task = None
if "run_complete" not in st.session_state:
    st.session_state.run_complete = False
if "viewing_previous_run" not in st.session_state:
    st.session_state.viewing_previous_run = False


def small_line():
    st.markdown(
        "<div style='border-top: 1px solid #bbb; margin-top: 4px; margin-bottom: 4px;'></div>",
        unsafe_allow_html=True
    )

def render_text(text):
    st.markdown(
        f"""
        <div style="
            background-color: #f5f5f5;
            color: black;
            padding: 1em;
            border-radius: 4px;
            border: 1px solid #ccc;
            font-family: monospace;
            white-space: pre-wrap;
            overflow-y: auto;
            height: 250px;
        ">
            {text}
        </div>
        """,
        unsafe_allow_html=True
    )

def read_jsonl(file_path):
    """Read a JSONL file and return list of entries"""
    if not os.path.exists(file_path):
        return []

    entries = []
    try:
        with open(file_path, "r") as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))
    except Exception as e:
        st.error(f"Error reading {file_path}: {e}")
    return entries


def read_output_json(file_path):
    """Read the final output JSON file"""
    if not os.path.exists(file_path):
        return None

    try:
        with open(file_path, "r") as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error reading output file: {e}")
        return None


def get_completed_runs():
    """Get list of completed runs from output directory"""
    output_dir = "output"
    if not os.path.exists(output_dir):
        return []

    completed_runs = []
    for run_folder in sorted(os.listdir(output_dir), reverse=True):
        run_path = os.path.join(output_dir, run_folder)
        if not os.path.isdir(run_path):
            continue

        # Check if output.json exists (indicating completed run)
        output_file = os.path.join(run_path, "output.json")
        if not os.path.exists(output_file):
            continue

        # Read the prompt
        prompt_file = os.path.join(run_path, "prompt.txt")
        if os.path.exists(prompt_file):
            try:
                with open(prompt_file, "r") as f:
                    prompt = f.read().strip()
                    # Truncate to first 50 chars
                    prompt_preview = prompt[:100] + "..." if len(prompt) > 100 else prompt
                    completed_runs.append({
                        "folder": run_folder,
                        "path": run_path,
                        "prompt": prompt,
                        "preview": f"{run_folder} - {prompt_preview}"
                    })
            except:
                continue

    return completed_runs


def load_previous_run(run_path):
    """Load a previous run's data into session state"""
    # Read the output.json to get metadata
    output_file = os.path.join(run_path, "output.json")
    output_data = read_output_json(output_file)

    if not output_data:
        st.error("Failed to load run data")
        return

    # Set session state
    st.session_state.output_dir = run_path
    st.session_state.viewing_previous_run = True
    st.session_state.agent_running = False
    st.session_state.run_complete = True

    # Load parameters from metadata
    metadata = output_data.get("metadata", {})
    models_used = metadata.get("models_used", {})

    # Read prompt
    prompt_file = os.path.join(run_path, "prompt.txt")
    if os.path.exists(prompt_file):
        with open(prompt_file, "r") as f:
            st.session_state.query = f.read()

    # Load model settings
    st.session_state.default_model = models_used.get("default", "gpt-4.1-mini")
    st.session_state.planning_model = models_used.get("planning", "gpt-4.1")
    st.session_state.final_model = models_used.get("final", "gpt-4.1")


async def run_agent(query, default_model, planning_model, final_model,
                   max_iterations, max_retries, retry_delay, output_dir):
    """Run the dataset agent asynchronously"""
    openai_key = os.getenv("OPENAI_API_KEY")
    serper_key = os.getenv("SERPER_API_KEY")

    try:
        async with DatasetAgent(
            openai_key,
            serper_key,
            default_model=default_model,
            planning_model=planning_model,
            final_model=final_model,
            max_iterations=max_iterations,
            max_retries=max_retries,
            retry_delay=retry_delay,
            output_dir=output_dir
        ) as agent:
            result = await agent.compile_dataset(query)
            return result
    except Exception as e:
        print(f"Agent error: {e}")  # This will appear in terminal/logs
        return None


def start_agent():
    """Start the agent in the background"""
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join("output", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    print(f"[DEBUG] Starting agent with output_dir: {output_dir}")  # Debug

    # Capture all session state values BEFORE starting the thread
    query = st.session_state.query
    default_model = st.session_state.default_model
    planning_model = st.session_state.planning_model
    final_model = st.session_state.final_model
    max_iterations = st.session_state.max_iterations
    max_retries = st.session_state.max_retries
    retry_delay = st.session_state.retry_delay

    print(f"[DEBUG] Query: {query}")  # Debug

    st.session_state.output_dir = output_dir
    st.session_state.agent_running = True
    st.session_state.run_complete = False
    st.session_state.viewing_previous_run = False

    # Start the async task
    async def run_wrapper():
        print(f"[DEBUG] run_wrapper started")  # Debug
        result = await run_agent(
            query,
            default_model,
            planning_model,
            final_model,
            max_iterations,
            max_retries,
            retry_delay,
            output_dir
        )
        print(f"[DEBUG] run_wrapper completed with result: {result is not None}")  # Debug

        return result

    # Run in background thread
    import threading
    import sys

    def run_in_thread():
        print(f"[DEBUG] Thread started", flush=True)  # Debug with flush
        sys.stdout.flush()  # Force flush
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(run_wrapper())
            print(f"[DEBUG] Thread completed successfully", flush=True)
        except Exception as e:
            print(f"[DEBUG] Thread error: {e}", flush=True)
        finally:
            sys.stdout.flush()

    thread = threading.Thread(target=run_in_thread, daemon=True)
    thread.start()
    print(f"[DEBUG] Thread spawned")  # Debug

def main():
    """Main Streamlit app function"""
    # Sidebar - Configuration
    with st.sidebar:
        st.title("🤖 Dataset Agent")
        small_line()


        # Previous runs dropdown
        st.subheader("Previous Runs")
        completed_runs = get_completed_runs()

        # Create options for dropdown
        run_options = ["-- New Run --"] + [run["preview"] for run in completed_runs]

        selected_run_index = st.selectbox(
            "Load a previous run:",
            range(len(run_options)),
            format_func=lambda i: run_options[i],
            key="selected_run_dropdown"
        )

        # Handle selection
        if selected_run_index > 0:
            # User selected a previous run
            selected_run = completed_runs[selected_run_index - 1]
            if not st.session_state.viewing_previous_run or st.session_state.output_dir != selected_run["path"]:
                load_previous_run(selected_run["path"])
                st.rerun()
        elif selected_run_index == 0 and st.session_state.viewing_previous_run:
            # User selected "New Run" while viewing previous run - reset
            st.session_state.viewing_previous_run = False
            st.session_state.output_dir = None
            st.session_state.run_complete = False
            st.rerun()

        small_line()
        st.subheader("Query")

        # Disable editing if viewing previous run
        query = st.text_area(
            "Enter your dataset query:",
            value=st.session_state.get("query", "find the weather prediction (high temp, low temp) in the cities of Berlin, Paris and New York for tomorrow"),
            height=100,
            key="query",
            disabled=st.session_state.viewing_previous_run
        )

        small_line()
        st.subheader("Model Configuration")

        model_options = ["gpt-4.1-mini", "gpt-4.1", "gpt-5-mini", "gpt-5"]
        default_model_value = st.session_state.get("default_model", "gpt-4.1-mini")
        default_model_index = model_options.index(default_model_value) if default_model_value in model_options else 0

        default_model = st.selectbox(
            "Default Model (execution):",
            model_options,
            index=default_model_index,
            key="default_model",
            disabled=st.session_state.viewing_previous_run
        )

        planning_model_value = st.session_state.get("planning_model", "gpt-4.1")
        planning_model_index = model_options.index(planning_model_value) if planning_model_value in model_options else 1

        planning_model = st.selectbox(
            "Planning Model:",
            model_options,
            index=planning_model_index,
            key="planning_model",
            disabled=st.session_state.viewing_previous_run
        )

        final_model_value = st.session_state.get("final_model", "gpt-4.1")
        final_model_index = model_options.index(final_model_value) if final_model_value in model_options else 1

        final_model = st.selectbox(
            "Final Formatting Model:",
            model_options,
            index=final_model_index,
            key="final_model",
            disabled=st.session_state.viewing_previous_run
        )

        small_line()
        st.subheader("Execution Parameters")

        max_iterations = st.number_input(
            "Max Iterations:",
            min_value=1,
            max_value=50,
            value=st.session_state.get("max_iterations", 20),
            key="max_iterations",
            disabled=st.session_state.viewing_previous_run
        )

        max_retries = st.number_input(
            "Max Retries:",
            min_value=1,
            max_value=10,
            value=st.session_state.get("max_retries", 3),
            key="max_retries",
            disabled=st.session_state.viewing_previous_run
        )

        retry_delay = st.number_input(
            "Retry Delay (seconds):",
            min_value=1,
            max_value=10,
            value=st.session_state.get("retry_delay", 2),
            key="retry_delay",
            disabled=st.session_state.viewing_previous_run
        )

        small_line()

        # Start button - only show if not viewing previous run
        if not st.session_state.viewing_previous_run:
            if not st.session_state.agent_running:
                if st.button("🚀 Start Agent", type="primary", width="stretch"):
                    start_agent()
            else:
                st.info("Agent is running...")
                if st.button("Stop", type="secondary", width="stretch"):
                    st.session_state.agent_running = False
                    st.session_state.output_dir = None
                    st.rerun()
        else:
            st.info("📂 Viewing previous run")

        # Status
        small_line()
        if st.session_state.viewing_previous_run:
            st.info("Status: Viewing Previous Run")
        elif st.session_state.agent_running:
            st.success("Status: Running")
        elif st.session_state.run_complete:
            st.success("Status: Completed")
        else:
            st.info("Status: Idle")

    # Main content
    st.title("Dataset Agent Monitor")

    if st.session_state.output_dir:

        # Show plan
        st.subheader("📝 Plan")
        plan_container = st.container()

        # Two columns for logs and results
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📃 Logs")
            logs_container = st.container()

        with col2:
            st.subheader("✅ Results")
            results_container = st.container()

        # Auto-refresh while running
        if st.session_state.agent_running or st.session_state.run_complete:
            # Read logs
            logs_file = os.path.join(st.session_state.output_dir, "logs.jsonl")
            logs = read_jsonl(logs_file)

            # read plan (load form txt file)
            plan_file = os.path.join(st.session_state.output_dir, "plan.txt")
            plan = None
            if os.path.exists(plan_file):
                with open(plan_file, "r") as f:
                    plan = f.read()

            with plan_container:
                if plan:
                    render_text(plan)
                else:
                    st.info("No plan yet...")

            with logs_container:
                if logs:
                    # Display in a scrollable text area
                    log_text = "\n".join([f"{entry['log']}" for entry in logs])
                    render_text(log_text)
                else:
                    st.info("No logs yet...")

            # Read results
            results_file = os.path.join(st.session_state.output_dir, "results.jsonl")
            results = read_jsonl(results_file)

            with results_container:
                if results:
                    # Display each result as JSON
                    result_text = "\n".join([json.dumps(entry['result'], indent=2) for entry in results])
                    render_text(result_text)
                    st.caption(f"Total results: {len(results)}")
                else:
                    st.info("No results yet...")

            # Check for final output
            output_file = os.path.join(st.session_state.output_dir, "output.json")
            output_data = read_output_json(output_file)

            if output_data:
                if st.session_state.agent_running:
                    st.session_state.agent_running = False
                    st.session_state.run_complete = True
                    st.rerun()

                small_line()
                st.subheader("📊 Final Results")

                # Metadata
                metadata = output_data.get("metadata", {})
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Total Entities", metadata.get("total_entities", 0))
                with col2:
                    st.metric("Iterations", metadata.get("iterations", 0))
                with col3:
                    cost_tracking = metadata.get("cost_tracking", {})
                    st.metric("Total Cost", cost_tracking.get("total_cost", "$0.00"))
                with col4:
                    runtime = cost_tracking.get("runtime_seconds", 0)
                    st.metric("Runtime", f"{runtime:.2f}s")

                # Data table
                data = output_data.get("data", [])
                if data:
                    st.markdown("### Dataset")
                    df = pd.DataFrame(data)
                    st.dataframe(df, width="stretch")

                    # Download button
                    st.download_button(
                        label="Download JSON",
                        data=json.dumps(output_data, indent=2),
                        file_name=f"dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json"
                    )
                else:
                    st.warning("No data entities found.")

            # Auto-refresh if still running
            if st.session_state.agent_running:
                time.sleep(1)
                st.rerun()
    else:
        # Welcome message
        st.info("👈 Configure your query and parameters in the sidebar, then click 'Start Agent' to begin.")

        st.markdown("""
        ### How it works:
    
        1. **Configure**: Set your dataset query and model parameters in the sidebar
        2. **Start**: Click the 'Start Agent' button to begin compilation
        3. **Monitor**: Watch real-time logs and results as the agent works
        4. **Results**: View the final dataset with metadata and download options
    
        ### Example Queries:
        - Find the CEOs of all companies in the S&P 500 whose share price is above $2,000
        - Find the input and output token costs of all thinking models that are available via an API
        - Find actions taken by US presidents that have affected press freedom in the US
        """)


if __name__ == "__main__":
    main()

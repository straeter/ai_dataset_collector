import asyncio
import json
import logging
import os
from typing import List, Dict, Any, Tuple

import aiohttp
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import AsyncOpenAI

# Load environment variables
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

logger = logging.getLogger(__name__)

from scrapegraphai.graphs import SmartScraperGraph

tools_spec = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Perform web searches",
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of search queries"
                    }
                },
                "required": ["queries"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Extract specific information from web pages",
            "parameters": {
                "type": "object",
                "properties": {
                    "urls_with_prompts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string"},
                                "prompt": {"type": "string"}
                            }
                        },
                        "description": "List of URLs with extraction prompts"
                    }
                },
                "required": ["urls_with_prompts"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "log",
            "description": "Add a note to the execution log",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "Log message"}
                },
                "required": ["note"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_result",
            "description": "Add a result entity to the dataset",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {
                        "type": "string",
                        "description": "Entity data as dumped json string"
                    }
                },
                "required": ["entity"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Complete the dataset compilation",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Final summary"}
                },
                "required": ["summary"]
            }
        }
    }
]


class Tools:
    """Async tool implementations for the agent"""

    def __init__(self, serper_key: str, max_retries: int = 3,
                 retry_delay: int = 2):
        self.serper_key = serper_key
        self.session = None
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def search(self, queries: List[str]) -> List[Dict[str, Any]]:
        """Batch web search using Serper API"""
        logger.info(f"Executing {len(queries)} searches: {queries}")
        results = []

        async def single_search(query: str) -> Dict[str, Any]:
            url = "https://google.serper.dev/search"
            headers = {
                "X-API-KEY": self.serper_key,
                "Content-Type": "application/json"
            }
            payload = {"q": query}

            for attempt in range(self.max_retries):
                try:
                    async with self.session.post(url, json=payload, headers=headers) as response:
                        if response.status == 200:
                            data = await response.json()
                            logger.debug(f"Search '{query}' returned {len(data.get('organic', []))} results")
                            return data
                        elif response.status == 429:  # Rate limit
                            await asyncio.sleep(self.retry_delay * (attempt + 1))
                        else:
                            logger.error(f"Search failed for '{query}': {response.status}")
                            return {"error": f"HTTP {response.status}"}
                except Exception as e:
                    logger.error(f"Search exception for '{query}': {e}")
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(self.retry_delay)
                    else:
                        return {"error": str(e)}

            return {"error": "Max retries exceeded"}

        # Execute searches in batches to avoid overwhelming the API
        batch_size = 5
        for i in range(0, len(queries), batch_size):
            batch = queries[i:i + batch_size]
            batch_results = await asyncio.gather(*[single_search(q) for q in batch])
            results.extend(batch_results)
            if i + batch_size < len(queries):
                await asyncio.sleep(1)  # Brief pause between batches

        return results

    async def read_with_scrapegraphai(self, url: str, prompt: str) -> Dict[str, Any]:
        """Try to read with ScrapeGraphAI first"""
        try:
            # Using ScrapeGraphAI
            graph_config = {
                "llm": {
                    "api_key": OPENAI_API_KEY,
                    "model": "openai/gpt-5-mini",
                },
                "verbose": False,  # Reduce verbosity
            }

            smart_scraper = SmartScraperGraph(
                prompt=prompt + "Return a valid JSON object. Use null for missing information, not 'NA'.",
                source=url,
                config=graph_config
            )

            # Run in thread pool since it might be sync
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, smart_scraper.run)

            # Clean up the result if it's a dict with 'content' key
            if isinstance(result, dict) and 'content' in result:
                result = result['content']

            logger.debug(f"ScrapeGraphAI extracted from {url}: {str(result)[:200]}...")
            return {"url": url, "content": result, "method": "scrapegraphai"}

        except Exception as e:
            logger.warning(f"ScrapeGraphAI failed for '{url}': {e}")
            return None

    async def read_with_beautifulsoup(self, url: str, prompt: str) -> Dict[str, Any]:
        """Fallback scraping with BeautifulSoup and GPT"""
        try:
            # Fetch the page content with various user agents
            user_agents = [
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            ]

            for user_agent in user_agents:
                headers = {'User-Agent': user_agent}

                try:
                    async with self.session.get(url, headers=headers, timeout=10) as response:
                        if response.status == 200:
                            html = await response.text()
                            break
                        elif response.status == 403:
                            logger.debug(f"403 with UA, trying next: {user_agent[:30]}...")
                            continue
                        else:
                            return {"url": url, "error": f"HTTP {response.status}"}
                except:
                    continue
            else:
                return {"url": url, "error": "All user agents failed"}

            # Parse with BeautifulSoup
            soup = BeautifulSoup(html, 'html.parser')

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            # Get text content
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)

            # Truncate to reasonable length (about 3000 words)
            words = text.split()
            if len(words) > 3000:
                text = ' '.join(words[:3000]) + "..."

            # Use GPT to extract structured information
            extraction_prompt = f"""Extract the following information from this webpage content:
{prompt}

Webpage URL: {url}
Content:
{text}

Return your response as a valid JSON object. If information is not found, use null instead of "NA"."""

            # Call OpenAI to extract information
            client = AsyncOpenAI(api_key=OPENAI_API_KEY)

            response = await client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[
                    {"role": "system", "content": "You are a data extraction expert. Always return valid JSON."},
                    {"role": "user", "content": extraction_prompt}
                ],
                temperature=0,
                response_format={"type": "json_object"}
            )

            extracted = json.loads(response.choices[0].message.content)
            logger.debug(f"BeautifulSoup+GPT extracted from {url}: {str(extracted)[:200]}...")
            return {"url": url, "content": extracted, "method": "beautifulsoup"}

        except asyncio.TimeoutError:
            logger.error(f"Timeout reading '{url}'")
            return {"url": url, "error": "Timeout"}
        except Exception as e:
            logger.error(f"BeautifulSoup read failed for '{url}': {e}")
            return {"url": url, "error": str(e)}

    async def read(self, urls_with_prompts: List[Tuple[str, str]], scrapegraphai: bool=False) -> List[Dict[str, Any]]:
        """Scrape web pages with ScrapeGraphAI primary, BeautifulSoup fallback"""
        logger.info(f"Reading {len(urls_with_prompts)} URLs:")
        for url, prompt in urls_with_prompts:
            logger.info(f"  - {url}: {prompt[:50]}...")

        results = []

        async def single_read(url: str, prompt: str) -> Dict[str, Any]:
            result = None

            # Try ScrapeGraphAI first if enabled
            if scrapegraphai:
                result = await self.read_with_scrapegraphai(url, prompt)
                # Fallback to BeautifulSoup if ScrapeGraphAI fails
                if result is None or result.get("error"):
                    logger.info(f"Falling back to BeautifulSoup for {url}")

            if result is None or result.get("error"):
                result = await self.read_with_beautifulsoup(url, prompt)

            return result

        # Process URLs in batches
        batch_size = 3
        for i in range(0, len(urls_with_prompts), batch_size):
            batch = urls_with_prompts[i:i + batch_size]
            batch_results = await asyncio.gather(*[single_read(url, prompt) for url, prompt in batch])
            results.extend(batch_results)
            if i + batch_size < len(urls_with_prompts):
                await asyncio.sleep(1)

        return results

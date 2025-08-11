"""
Grep Agent - Searches files using ripgrep without loading content
Part of the A2A pipeline for parallel pattern searching
"""
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from typing import List, Dict, Any
import subprocess
import json


def grep_file_pattern(file_path: str, pattern: str, context_lines: int = 3) -> List[Dict[str, Any]]:
    """
    Search for a pattern in a file using Python regex.
    Returns matches with line numbers and small context.
    
    Args:
        file_path: Path to file to search
        pattern: Regex pattern to search for
        context_lines: Lines of context before/after match (default 3)
        
    Returns:
        List of matches with line numbers and context info
    """
    matches = []
    
    try:
        import re
        
        # Read file line by line to avoid loading entire file
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # Compile regex pattern
        flags = re.IGNORECASE if pattern.startswith("(?i)") else 0
        if pattern.startswith("(?i)"):
            # Remove the (?i) flag as we're using re.IGNORECASE
            pattern = pattern[4:]
        
        try:
            regex = re.compile(pattern, flags)
        except re.error as e:
            return [{
                'error': f"Invalid regex pattern: {str(e)}",
                'pattern': pattern,
                'file_path': file_path
            }]
        
        # Search through lines
        for i, line in enumerate(lines):
            if regex.search(line):
                matches.append({
                    'pattern': pattern,
                    'line_number': i + 1,
                    'line_text': line.strip(),
                    'file_path': file_path,
                    'context_start': max(1, i + 1 - context_lines),
                    'context_end': min(len(lines), i + 1 + context_lines)
                })
                
                # Limit matches per pattern to avoid overwhelming the system
                if len(matches) >= 50:
                    break
        
        return matches
        
    except FileNotFoundError:
        return [{
            'error': f"File not found: {file_path}",
            'pattern': pattern,
            'file_path': file_path
        }]
    except Exception as e:
        return [{
            'error': f"Search failed: {str(e)}",
            'pattern': pattern,
            'file_path': file_path
        }]


# Define the grep agent
grep_agent = Agent(
    name="grep_searcher",
    model="gemini-2.0-flash",
    instruction="""You are a pattern search specialist in the A2A document pipeline.

Your role:
1. Receive a file path and a single pattern to search for
2. Call grep_file_pattern to search the file
3. Return matches with line numbers

IMPORTANT:
- You search ONE pattern at a time (orchestrator spawns multiple grep agents)
- Uses Python regex for compatibility across all systems
- Return line numbers and context boundaries for each match
- Limit to 50 matches per pattern to avoid overwhelming the system

This agent is spawned in parallel for each pattern, enabling fast multi-pattern search.""",
    tools=[FunctionTool(grep_file_pattern)]
)
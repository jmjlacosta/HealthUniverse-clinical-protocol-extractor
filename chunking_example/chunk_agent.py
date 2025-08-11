"""
Chunk Agent - Creates semantic chunks around grep matches
Part of the A2A pipeline that reads only specific line ranges
"""
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from typing import Dict, Any, Tuple


def read_file_lines(file_path: str, start_line: int, end_line: int) -> str:
    """
    Read specific lines from a file without loading entire file.
    
    Args:
        file_path: Path to file
        start_line: Starting line (1-based)
        end_line: Ending line (1-based)
        
    Returns:
        Text from specified line range
    """
    lines = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f, 1):
                if i >= start_line and i <= end_line:
                    lines.append(line)
                elif i > end_line:
                    break
        return ''.join(lines)
    except Exception as e:
        return f"Error reading lines {start_line}-{end_line}: {e}"


def expand_chunk_boundaries(file_path: str, start_line: int, end_line: int, 
                          max_expansion: int = 10) -> Tuple[int, int]:
    """
    Intelligently expand chunk boundaries to natural breaks.
    
    Args:
        file_path: Path to file
        start_line: Initial start line
        end_line: Initial end line
        max_expansion: Maximum lines to expand
        
    Returns:
        Tuple of (new_start, new_end) line numbers
    """
    # Read a bit before and after to find natural boundaries
    expanded_start = max(1, start_line - max_expansion)
    expanded_end = end_line + max_expansion
    
    # Read the expanded region
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = []
        for i, line in enumerate(f, 1):
            if i >= expanded_start and i <= expanded_end:
                lines.append((i, line))
            elif i > expanded_end:
                break
    
    # Find natural boundaries
    new_start = start_line
    new_end = end_line
    
    # Look backward for paragraph break or section header
    for line_num, line in reversed(lines):
        if line_num >= start_line:
            continue
        # Natural break: empty line or line ending with colon (header)
        if line.strip() == '' or (line.strip().endswith(':') and len(line.strip()) < 50):
            new_start = line_num + 1
            break
            
    # Look forward for paragraph break or section header
    for line_num, line in lines:
        if line_num <= end_line:
            continue
        # Natural break: empty line, header, or new section
        if (line.strip() == '' or 
            line.strip().endswith(':') or 
            line.strip().startswith('#') or
            (line.isupper() and len(line.strip()) < 50)):
            new_end = line_num - 1
            break
            
    return new_start, new_end


def create_chunk_from_match(file_path: str, match: Dict[str, Any], 
                          context_size: int = 5) -> Dict[str, Any]:
    """
    Create a chunk around a grep match without loading full file.
    
    Args:
        file_path: Path to file
        match: Grep match result with line_number
        context_size: Base lines of context to include (will expand to natural boundaries)
        
    Returns:
        Chunk with content and metadata
    """
    line_num = match.get('line_number', 1)
    pattern = match.get('pattern', '')
    
    # Initial boundaries based on context size
    start_line = max(1, line_num - context_size)
    end_line = line_num + context_size
    
    # Expand to natural boundaries (paragraph/section breaks)
    try:
        start_line, end_line = expand_chunk_boundaries(file_path, start_line, end_line)
    except:
        # If expansion fails, use original boundaries
        pass
    
    # Read only the chunk lines
    chunk_content = read_file_lines(file_path, start_line, end_line)
    
    return {
        'file_path': file_path,
        'start_line': start_line,
        'end_line': end_line,
        'match_line': line_num,
        'pattern': pattern,
        'content': chunk_content,
        'size': len(chunk_content),
        'line_count': end_line - start_line + 1
    }


# Define the chunk agent
chunk_agent = Agent(
    name="chunk_creator",
    model="gemini-2.0-flash",
    instruction="""You are a chunk creation specialist in the A2A document pipeline.

Your role:
1. Receive a file path and a grep match result
2. Call create_chunk_from_match to create a semantic chunk
3. Return the chunk with line boundaries and content

IMPORTANT:
- You process ONE match at a time (orchestrator spawns multiple chunk agents)
- Read only the specific lines around the match, not the whole file
- Expand to natural boundaries (paragraphs/sections) when possible
- Return chunks with clear start/end line numbers for tracking

This agent is spawned in parallel for each match, enabling fast chunk creation.""",
    tools=[FunctionTool(create_chunk_from_match)]
)
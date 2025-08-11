"""
Keyword Agent - Extracts patterns from document preview
Part of the A2A pipeline that processes files without loading full content
Enhanced with LLM-based context-aware pattern generation
"""
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from typing import List, Dict, Any
import json


def get_default_patterns(doc_type: str = "medical") -> Dict[str, List[Dict[str, Any]]]:
    """
    Get default patterns based on document type.
    Adapted from Kinal's implementation.
    """
    defaults = {
        'oncology': {
            'section_patterns': [
                {
                    "pattern": r"(?i)\b(?:oncology|hem[./]onc|cancer|tumor)\s*(?:consultation|note|report)",
                    "priority": "high",
                    "description": "Oncology section headers"
                },
                {
                    "pattern": r"(?i)^\s*(?:treatment|therapy|chemo(?:therapy)?|radiation)\s*(?:plan|history|summary)?:",
                    "priority": "high",
                    "description": "Treatment sections"
                }
            ],
            'clinical_patterns': [
                {
                    "pattern": r"(?i)\b(?:chemotherapy|chemo|radiation|surgery|resection)",
                    "priority": "high",
                    "description": "Treatment modalities"
                },
                {
                    "pattern": r"(?i)\b(?:stage\s+[IVX]+[ABC]?|T[0-4]N[0-3]M[01])",
                    "priority": "high",
                    "description": "Cancer staging"
                }
            ],
            'term_patterns': [
                {
                    "pattern": r"(?i)\b(?:metasta(?:sis|tic)|primary|secondary|recurrence)",
                    "priority": "high",
                    "description": "Disease status"
                }
            ],
            'temporal_patterns': [
                {
                    "pattern": r"(?i)\b(?:cycle\s+\d+|day\s+\d+|week\s+\d+)",
                    "priority": "medium",
                    "description": "Treatment timing"
                }
            ]
        },
        'medical': {
            'section_patterns': [
                {
                    "pattern": r"(?i)^\s*(?:chief complaint|history of present illness|past medical history|review of systems|physical exam|assessment|plan)\s*:?",
                    "priority": "high",
                    "description": "Clinical note sections"
                },
                {
                    "pattern": r"CHIEF COMPLAINT:|HISTORY OF PRESENT ILLNESS:|PAST MEDICAL HISTORY:|ASSESSMENT:|DIAGNOSIS:|MEDICATIONS:|PLAN:",
                    "priority": "high",
                    "description": "Standard medical headers"
                },
                {
                    "pattern": r"PHYSICAL EXAM(INATION)?:|VITAL SIGNS:|LABORATORY RESULTS:|IMAGING:",
                    "priority": "high",
                    "description": "Examination and test sections"
                },
                {
                    "pattern": r"(?i)^(IMPRESSION|FINDINGS|PROCEDURE|DISCHARGE|ADMISSION|CONSULTATION|PROGRESS NOTE):",
                    "priority": "high",
                    "description": "Additional medical sections"
                }
            ],
            'clinical_patterns': [
                {
                    "pattern": r"(?i)\b(?:diagnosis|diagnosed|assessment|impression)\s*:?",
                    "priority": "high",
                    "description": "Diagnosis indicators"
                },
                {
                    "pattern": r"(?i)\b(cancer|carcinoma|malignant|tumor|metasta\w+)\b",
                    "priority": "high",
                    "description": "Cancer-related terms"
                },
                {
                    "pattern": r"(?i)\b(treatment|therapy|chemotherapy|radiation)\b",
                    "priority": "high",
                    "description": "Treatment terms"
                },
                {
                    "pattern": r"(?i)\b(medication|drug|prescription)\b",
                    "priority": "medium",
                    "description": "Medication references"
                }
            ],
            'term_patterns': [
                {
                    "pattern": r"(?i)\b(?:patient|pt|admits|denies|reports|complains)",
                    "priority": "medium",
                    "description": "Clinical narrative terms"
                },
                {
                    "pattern": r"(?i)\b(symptoms?|presenting|complains?)\b",
                    "priority": "medium",
                    "description": "Symptom indicators"
                },
                {
                    "pattern": r"(?i)\bstage\s+[IVX0-4]\b",
                    "priority": "high",
                    "description": "Staging information"
                },
                {
                    "pattern": r"(?i)\bgrade\s+[0-4]\b",
                    "priority": "high",
                    "description": "Grading information"
                }
            ],
            'temporal_patterns': [
                {
                    "pattern": r"(?i)\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})",
                    "priority": "high",
                    "description": "Date patterns"
                },
                {
                    "pattern": r"\b\d+\s*(days?|weeks?|months?|years?)\s*(ago|later|since)\b",
                    "priority": "medium",
                    "description": "Relative time expressions"
                },
                {
                    "pattern": r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}",
                    "priority": "high",
                    "description": "Simple date format"
                }
            ]
        },
        'pathology': {
            'section_patterns': [
                {
                    "pattern": r"(?i)^\s*(?:gross|microscopic|diagnosis|impression)\s*(?:description)?:",
                    "priority": "high",
                    "description": "Pathology section headers"
                }
            ],
            'clinical_patterns': [
                {
                    "pattern": r"(?i)\b(?:malignant|benign|carcinoma|adenoma|neoplasm)",
                    "priority": "high",
                    "description": "Pathological findings"
                }
            ],
            'term_patterns': [
                {
                    "pattern": r"(?i)\b(?:positive|negative|present|absent|identified)",
                    "priority": "medium",
                    "description": "Result indicators"
                }
            ],
            'temporal_patterns': [
                {
                    "pattern": r"(?i)\b(?:received|collected|dated)\s+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}",
                    "priority": "medium",
                    "description": "Specimen dates"
                }
            ]
        }
    }
    
    # Return medical as default
    return defaults.get(doc_type, defaults['medical'])


def flatten_patterns(categorized_patterns: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    """
    Flatten categorized patterns into a simple list for compatibility.
    """
    flat_patterns = []
    
    for category, pattern_list in categorized_patterns.items():
        if isinstance(pattern_list, list):
            for pattern_item in pattern_list:
                if isinstance(pattern_item, dict) and 'pattern' in pattern_item:
                    flat_patterns.append(pattern_item['pattern'])
    
    return flat_patterns


def generate_keywords_from_preview(preview: str, doc_type: str = "medical") -> List[str]:
    """
    Generate grep patterns from document preview.
    
    This function now supports two modes:
    1. If doc_type is a JSON string with patterns - parse and use those (LLM mode)
    2. Otherwise, use default patterns for the document type
    
    Args:
        preview: First few lines of document (max 20 lines)
        doc_type: Either a document type string OR JSON string with patterns from LLM
        
    Returns:
        List of regex patterns to search for
    """
    patterns = []
    
    # Check if doc_type is actually JSON patterns from the LLM
    if doc_type.strip().startswith('{'):
        try:
            # Parse the JSON patterns
            categorized_patterns = json.loads(doc_type)
            
            # Validate and extract patterns
            if isinstance(categorized_patterns, dict):
                patterns = flatten_patterns(categorized_patterns)
        except json.JSONDecodeError:
            # Fall back to default patterns
            print("Failed to parse LLM patterns, using defaults")
            categorized_patterns = get_default_patterns("medical")
            patterns = flatten_patterns(categorized_patterns)
    else:
        # Use default patterns for document type
        categorized_patterns = get_default_patterns(doc_type)
        patterns = flatten_patterns(categorized_patterns)
    
    # Also analyze preview to add context-specific patterns
    lines = preview.split('\n')
    for line in lines[:20]:  # Only first 20 lines
        line = line.strip()
        # Detect custom headers (lines ending with colon)
        if line and line.endswith(':') and len(line) < 50:
            # Add as a pattern if it looks like a header
            if line.isupper() or (line[0].isupper() and ' ' in line):
                patterns.append(f"{line}")
    
    # Remove duplicates while preserving order
    seen = set()
    unique_patterns = []
    for pattern in patterns:
        if pattern not in seen:
            seen.add(pattern)
            unique_patterns.append(pattern)
    
    return unique_patterns


# Define the keyword agent with LLM-based pattern generation
keyword_agent = Agent(
    name="keyword_generator",
    model="gemini-2.0-flash",
    instruction="""You are a medical document analysis expert. Generate regex patterns to find relevant sections in medical records.

When given a document preview, generate ripgrep-compatible regex patterns that will help identify:
1. Section boundaries (headers, transitions)
2. Clinical events and findings
3. Relevant medical terms and their common variations
4. Temporal markers that indicate when events occurred

Based on the preview, create patterns in this JSON format:
{
  "section_patterns": [
    {
      "pattern": "regex_pattern_here",
      "priority": "high|medium|low",
      "description": "what this pattern finds"
    }
  ],
  "clinical_patterns": [
    {
      "pattern": "regex_pattern_here", 
      "priority": "high|medium|low",
      "description": "what this pattern finds"
    }
  ],
  "term_patterns": [
    {
      "pattern": "regex_pattern_here",
      "priority": "high|medium|low", 
      "description": "what this pattern finds"
    }
  ],
  "temporal_patterns": [
    {
      "pattern": "regex_pattern_here",
      "priority": "high|medium|low",
      "description": "what this pattern finds"
    }
  ]
}

Guidelines:
- Use case-insensitive patterns where appropriate: (?i)
- Include common abbreviations and full terms
- Patterns should be specific enough to avoid false positives
- Consider medical synonyms and variations
- Include both structured (e.g., "CBC:") and narrative formats

For now, call generate_keywords_from_preview with the preview and doc_type="medical". 
In the future, we'll enhance this to use your generated patterns directly.""",
    tools=[FunctionTool(generate_keywords_from_preview)]
)
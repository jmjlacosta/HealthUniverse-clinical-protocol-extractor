"""
Keyword-based document chunking system for clinical trial PDFs.
Creates dynamic chunks around keyword matches instead of fixed-size chunks.
"""

import re
import logging
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
import json
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)

@dataclass
class IndexEntry:
    """Represents an entry in a document index/TOC"""
    title: str
    page_number: Optional[int]
    line_number: int
    level: int  # 0 for main sections, 1 for subsections, etc.
    
@dataclass 
class IndexInfo:
    """Information extracted from document index/TOC"""
    entries: List[IndexEntry]
    start_line: int
    end_line: int
    has_page_numbers: bool

@dataclass
class KeywordChunk:
    """Represents a chunk created around keyword matches"""
    chunk_id: int
    text: str
    start_line: int
    end_line: int
    matched_patterns: List[str]
    potential_fields: List[str]
    confidence_scores: Dict[str, float]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return {
            'chunk_id': self.chunk_id,
            'text': self.text,
            'start_line': self.start_line,
            'end_line': self.end_line,
            'matched_patterns': self.matched_patterns,
            'potential_fields': self.potential_fields,
            'confidence_scores': self.confidence_scores
        }


class KeywordChunker:
    """
    Creates focused chunks around keyword matches for efficient field extraction.
    Based on the chunking_example pattern.
    """
    
    # Clinical trial field patterns based on CTGOV_FIELD_MAPPING
    FIELD_PATTERNS = {
        'nct_number': [
            r'(?i)NCT\d{8}',
            r'(?i)clinicaltrials\.gov[^\s]*NCT\d{8}',
            r'(?i)trial.{0,10}identifier',
            r'(?i)study.{0,10}identifier'
        ],
        'study_title': [
            r'(?i)(?:official|study|protocol).{0,10}title',
            r'(?i)title\s*:',
            r'(?i)study\s+name'
        ],
        'brief_summary': [
            r'(?i)brief.{0,10}summary',
            r'(?i)summary\s*:',
            r'(?i)study.{0,10}summary',
            r'(?i)synopsis'
        ],
        'conditions': [
            r'(?i)condition\(s\)',
            r'(?i)disease\(s\)',
            r'(?i)indication\(s\)',
            r'(?i)medical.{0,10}condition'
        ],
        'interventions': [
            r'(?i)intervention\(s\)',
            r'(?i)treatment\(s\)',
            r'(?i)study.{0,10}drug',
            r'(?i)investigational.{0,10}product'
        ],
        'primary_outcome_measures': [
            # Specific primary patterns
            r'(?i)primary.{0,20}outcome',
            r'(?i)primary.{0,20}endpoint',
            r'(?i)primary.{0,20}efficacy',
            r'(?i)primary.{0,20}objective',
            r'(?i)primary.{0,20}measure',
            r'(?i)main.{0,20}outcome',
            r'(?i)main.{0,20}endpoint',
            r'(?i)key.{0,20}efficacy',
            r'(?i)principal.{0,20}endpoint',
            r'(?i)1\.?\s*primary',
            r'(?i)section.{0,20}primary.{0,20}outcome',
            r'(?i)section.{0,20}primary.{0,20}endpoint',
            # Broad endpoint patterns that might contain both
            r'(?i)^\s*endpoints?\s*$',
            r'(?i)^\s*endpoints?\s*:',
            r'(?i)study\s+endpoints?',
            r'(?i)clinical\s+endpoints?',
            r'(?i)efficacy\s+endpoints?',
            r'(?i)trial\s+endpoints?',
            r'(?i)^\s*outcomes?\s*$',
            r'(?i)^\s*outcomes?\s*:',
            r'(?i)study\s+outcomes?',
            r'(?i)clinical\s+outcomes?',
            r'(?i)efficacy\s+outcomes?',
            r'(?i)efficacy\s+parameters?',
            r'(?i)efficacy\s+measures?',
            r'(?i)efficacy\s+assessments?',
            r'(?i)efficacy\s+variables?',
            r'(?i)efficacy\s+criteria'
        ],
        'secondary_outcome_measures': [
            # Specific secondary patterns
            r'(?i)secondary.{0,20}outcome',
            r'(?i)secondary.{0,20}endpoint',
            r'(?i)secondary.{0,20}efficacy',
            r'(?i)secondary.{0,20}objective',
            r'(?i)secondary.{0,20}measure',
            r'(?i)additional.{0,20}outcome',
            r'(?i)additional.{0,20}endpoint',
            r'(?i)exploratory.{0,20}outcome',
            r'(?i)exploratory.{0,20}endpoint',
            r'(?i)2\.?\s*secondary',
            r'(?i)section.{0,20}secondary.{0,20}outcome',
            r'(?i)section.{0,20}secondary.{0,20}endpoint',
            # Same broad patterns as primary (will catch sections with both)
            r'(?i)^\s*endpoints?\s*$',
            r'(?i)^\s*endpoints?\s*:',
            r'(?i)study\s+endpoints?',
            r'(?i)clinical\s+endpoints?',
            r'(?i)efficacy\s+endpoints?',
            r'(?i)trial\s+endpoints?',
            r'(?i)^\s*outcomes?\s*$',
            r'(?i)^\s*outcomes?\s*:',
            r'(?i)study\s+outcomes?',
            r'(?i)clinical\s+outcomes?',
            r'(?i)efficacy\s+outcomes?',
            r'(?i)other\s+endpoints?',
            r'(?i)tertiary\s+endpoints?',
            r'(?i)safety\s+endpoints?',
            r'(?i)exploratory\s+analyses'
        ],
        'sponsor': [
            r'(?i)sponsor(?:\s*:|\s+name)',
            r'(?i)sponsored\s+by',
            r'(?i)study\s+sponsor'
        ],
        'enrollment': [
            r'(?i)enrollment',
            r'(?i)number.{0,10}subjects',
            r'(?i)sample.{0,10}size',
            r'(?i)participants?\s+planned'
        ],
        'eligibility_criteria': [
            r'(?i)eligibility.{0,10}criteria',
            r'(?i)inclusion.{0,10}criteria',
            r'(?i)exclusion.{0,10}criteria',
            r'(?i)subject.{0,10}selection'
        ],
        'study_design': [
            r'(?i)study.{0,10}design',
            r'(?i)trial.{0,10}design',
            r'(?i)study.{0,10}type',
            r'(?i)randomized|blinded|placebo'
        ],
        'phases': [
            r'(?i)phase\s+[IVX0-4]',
            r'(?i)study.{0,10}phase',
            r'(?i)clinical.{0,10}phase'
        ]
    }
    
    def __init__(self, context_lines: int = 50, max_chunk_size: int = 2000):
        """
        Initialize the keyword chunker.
        
        Args:
            context_lines: Number of lines to include around matches
            max_chunk_size: Maximum lines per chunk
        """
        self.context_lines = context_lines
        self.max_chunk_size = max_chunk_size
        self.openai_client = None
        
        # Try to initialize OpenAI client
        try:
            import os
            from openai import OpenAI
            api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
            if api_key:
                self.openai_client = OpenAI(api_key=api_key)
        except ImportError:
            logger.warning("OpenAI not available for chunk field identification")
    
    def detect_index_section(self, text: str, max_lines: int = 200) -> Optional[IndexInfo]:
        """
        Detect and extract index/table of contents from document.
        
        Args:
            text: Document text to analyze
            max_lines: Maximum number of lines to check for index
            
        Returns:
            IndexInfo if index found, None otherwise
        """
        lines = text.split('\n')[:max_lines]
        
        # Patterns that indicate start of index/TOC
        index_start_patterns = [
            r'(?i)^\s*table\s+of\s+contents?\s*$',
            r'(?i)^\s*contents?\s*$',
            r'(?i)^\s*index\s*$',
            r'(?i)^\s*outline\s*$'
        ]
        
        # Find potential index start
        index_start_line = None
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            for pattern in index_start_patterns:
                if re.match(pattern, line_stripped):
                    index_start_line = i
                    logger.info(f"Found potential index/TOC at line {i}: {line_stripped}")
                    break
            if index_start_line is not None:
                break
        
        if index_start_line is None:
            # Try to detect index by pattern (multiple lines with page numbers)
            page_ref_pattern = r'(.+?)[\s\.]+(\d+)\s*$'
            consecutive_page_refs = 0
            
            for i in range(len(lines) - 10):
                matches_in_window = 0
                for j in range(i, min(i + 10, len(lines))):
                    if re.match(page_ref_pattern, lines[j]):
                        matches_in_window += 1
                
                if matches_in_window >= 5:  # At least 5 page references in 10 lines
                    index_start_line = i
                    logger.info(f"Detected index by pattern at line {i}")
                    break
        
        if index_start_line is None:
            return None
        
        # Parse index entries
        entries = []
        has_page_numbers = False
        index_end_line = index_start_line
        
        # Pattern for index entries with page numbers
        entry_patterns = [
            # "Section Title.....23" or "Section Title - - - 23"
            r'^(\s*)(.+?)[\s\.:\-]+(\d+)\s*$',
            # "1. Section Title    23"
            r'^(\s*)(\d+\.?\s*.+?)\s+(\d+)\s*$',
            # "Section Title (page 23)"
            r'^(\s*)(.+?)\s*\(page\s*(\d+)\)\s*$'
        ]
        
        # Pattern for entries without page numbers
        no_page_patterns = [
            r'^(\s*)(\d+\.?\s+.+)$',  # "1. Section Title"
            r'^(\s*)([A-Z][^.]+)$',    # "SECTION TITLE"
            r'^(\s*)(.+:)\s*$'         # "Section Title:"
        ]
        
        current_line = index_start_line + 1
        while current_line < len(lines) and current_line < index_start_line + 100:
            line = lines[current_line]
            line_stripped = line.rstrip()
            
            # Stop if we hit empty lines or new major section
            if not line_stripped and current_line > index_start_line + 5:
                # Check if truly end of index
                if current_line + 2 < len(lines):
                    next_lines = [lines[current_line + i].strip() for i in range(1, 3)]
                    if all(not l or not any(re.match(p, l) for p in entry_patterns + no_page_patterns) for l in next_lines):
                        break
            
            # Try to match entry with page number
            matched = False
            for pattern in entry_patterns:
                match = re.match(pattern, line_stripped)
                if match:
                    indent = len(match.group(1))
                    title = match.group(2).strip()
                    page_num = int(match.group(3))
                    
                    # Determine level based on indentation
                    level = indent // 2  # Rough heuristic
                    
                    entries.append(IndexEntry(
                        title=title,
                        page_number=page_num,
                        line_number=current_line,
                        level=level
                    ))
                    has_page_numbers = True
                    matched = True
                    index_end_line = current_line
                    break
            
            # If no page number, try patterns without page numbers
            if not matched and line_stripped:
                for pattern in no_page_patterns:
                    match = re.match(pattern, line_stripped)
                    if match:
                        indent = len(match.group(1))
                        title = match.group(2).strip()
                        level = indent // 2
                        
                        entries.append(IndexEntry(
                            title=title,
                            page_number=None,
                            line_number=current_line,
                            level=level
                        ))
                        matched = True
                        index_end_line = current_line
                        break
            
            current_line += 1
        
        if entries:
            logger.info(f"Extracted {len(entries)} index entries from lines {index_start_line}-{index_end_line}")
            return IndexInfo(
                entries=entries,
                start_line=index_start_line,
                end_line=index_end_line,
                has_page_numbers=has_page_numbers
            )
        
        return None
    
    def parse_index_for_keywords(self, index_info: IndexInfo, field_names: Optional[List[str]] = None) -> Dict[str, List[str]]:
        """
        Extract keywords and field mappings from index entries.
        
        Args:
            index_info: Parsed index information
            field_names: Optional list of target fields to map
            
        Returns:
            Dictionary mapping field names to relevant index keywords
        """
        field_keywords = {}
        
        # Map common index terms to field names
        index_to_field_mapping = {
            'primary_outcome_measures': [
                r'(?i)primary\s+(outcome|endpoint)',
                r'(?i)main\s+(outcome|endpoint)',
                r'(?i)efficacy\s+endpoint',
                r'(?i)primary\s+efficacy',
                r'(?i)endpoints?$'  # Generic endpoints often contain both
            ],
            'secondary_outcome_measures': [
                r'(?i)secondary\s+(outcome|endpoint)',
                r'(?i)additional\s+(outcome|endpoint)',
                r'(?i)exploratory\s+endpoint',
                r'(?i)secondary\s+efficacy',
                r'(?i)endpoints?$'  # Generic endpoints often contain both
            ],
            'eligibility_criteria': [
                r'(?i)eligibility',
                r'(?i)inclusion\s+criteria',
                r'(?i)exclusion\s+criteria',
                r'(?i)patient\s+selection',
                r'(?i)subject\s+selection'
            ],
            'study_design': [
                r'(?i)study\s+design',
                r'(?i)trial\s+design',
                r'(?i)methodology',
                r'(?i)randomization',
                r'(?i)blinding'
            ],
            'enrollment': [
                r'(?i)sample\s+size',
                r'(?i)enrollment',
                r'(?i)number\s+of\s+(patients|subjects)',
                r'(?i)statistical\s+considerations'
            ],
            'interventions': [
                r'(?i)intervention',
                r'(?i)treatment',
                r'(?i)study\s+(drug|medication)',
                r'(?i)dosing',
                r'(?i)administration'
            ],
            'sponsor': [
                r'(?i)sponsor',
                r'(?i)funding',
                r'(?i)organization'
            ],
            'brief_summary': [
                r'(?i)summary',
                r'(?i)synopsis',
                r'(?i)overview',
                r'(?i)abstract',
                r'(?i)background'
            ]
        }
        
        # Check each index entry against patterns
        for entry in index_info.entries:
            title_lower = entry.title.lower()
            
            # For each field, check if this entry matches
            for field, patterns in index_to_field_mapping.items():
                if field_names and field not in field_names:
                    continue
                    
                for pattern in patterns:
                    if re.search(pattern, entry.title, re.IGNORECASE):
                        if field not in field_keywords:
                            field_keywords[field] = []
                        
                        # Add the exact title as a keyword
                        field_keywords[field].append(re.escape(entry.title))
                        
                        # Also add a more flexible pattern
                        field_keywords[field].append(f"(?i){re.escape(entry.title)}")
                        
                        # If it has a page number, note it for later use
                        if entry.page_number:
                            logger.info(f"Index maps '{entry.title}' to {field} at page {entry.page_number}")
                        break
        
        return field_keywords
    
    def sample_content_by_index(self, text: str, index_info: IndexInfo, target_fields: List[str]) -> str:
        """
        Sample content from pages referenced in index for target fields.
        
        Args:
            text: Full document text  
            index_info: Parsed index information
            target_fields: Fields we're looking for
            
        Returns:
            Sampled content from relevant pages
        """
        if not index_info.has_page_numbers:
            logger.info("Index has no page numbers, cannot sample by page")
            return text[:4000]  # Return larger preview
        
        # Find relevant entries for our target fields
        field_keywords = self.parse_index_for_keywords(index_info, target_fields)
        relevant_pages = set()
        
        for field, keywords in field_keywords.items():
            for entry in index_info.entries:
                if entry.page_number and any(re.search(kw, entry.title, re.IGNORECASE) for kw in keywords):
                    relevant_pages.add(entry.page_number)
        
        if not relevant_pages:
            # No specific pages found, sample from various pages mentioned
            all_pages = [e.page_number for e in index_info.entries if e.page_number]
            if all_pages:
                # Sample from beginning, middle, and end of referenced pages
                relevant_pages = {
                    min(all_pages),
                    all_pages[len(all_pages)//2],
                    max(all_pages)
                }
        
        logger.info(f"Sampling content from pages: {sorted(relevant_pages)}")
        
        # Try to detect page markers in text
        page_pattern = r'(?:^|\n)\s*(?:Page|page|PAGE)\s*(\d+)\s*(?:\n|$)'
        page_markers = []
        
        for match in re.finditer(page_pattern, text):
            page_num = int(match.group(1))
            page_markers.append((page_num, match.start()))
        
        # If no page markers found, estimate based on text position
        if not page_markers:
            logger.info("No page markers found, estimating page positions")
            # Rough estimate: assume ~3000 chars per page
            chars_per_page = 3000
            sampled_content = []
            
            for page_num in sorted(relevant_pages):
                # Estimate position
                start_pos = (page_num - 1) * chars_per_page
                end_pos = min(start_pos + chars_per_page, len(text))
                
                if start_pos < len(text):
                    sampled_content.append(f"\n--- Estimated content from page {page_num} ---\n")
                    sampled_content.append(text[start_pos:end_pos])
            
            return '\n'.join(sampled_content)[:8000]
        
        # Sample content around page markers
        sampled_content = []
        page_markers.sort(key=lambda x: x[1])  # Sort by position
        
        for target_page in sorted(relevant_pages):
            # Find closest page marker
            closest_marker = None
            for page_num, pos in page_markers:
                if page_num >= target_page:
                    closest_marker = (page_num, pos)
                    break
            
            if closest_marker and closest_marker[0] == target_page:
                # Found exact page
                start_pos = closest_marker[1]
                # Find next page marker or use 3000 chars
                next_marker = None
                for page_num, pos in page_markers:
                    if pos > start_pos:
                        next_marker = pos
                        break
                
                end_pos = next_marker if next_marker else min(start_pos + 3000, len(text))
                sampled_content.append(f"\n--- Content from page {target_page} ---\n")
                sampled_content.append(text[start_pos:end_pos])
        
        return '\n'.join(sampled_content)[:8000]
    
    def generate_keywords(self, document_preview: str, filename: str = "", 
                         field_names: Optional[List[str]] = None,
                         field_descriptions: Optional[Dict[str, str]] = None,
                         full_text: Optional[str] = None) -> List[str]:
        """
        Generate keyword patterns based on document preview and context.
        
        Args:
            document_preview: First few lines of the document
            filename: Name of the file being processed
            field_names: List of field names we're trying to extract
            field_descriptions: Dictionary mapping field names to their descriptions
            full_text: Optional full document text for index detection
            
        Returns:
            List of regex patterns to search for
        """
        patterns = []
        
        # Check for index/TOC if full text provided
        index_keywords = {}
        if full_text:
            index_info = self.detect_index_section(full_text)
            if index_info:
                logger.info(f"Found index/TOC with {len(index_info.entries)} entries")
                index_keywords = self.parse_index_for_keywords(index_info, field_names)
                
                # Add keywords from index
                for field, keywords in index_keywords.items():
                    patterns.extend(keywords)
                
                # Also use sampled content for better preview
                if field_names and index_info.has_page_numbers:
                    sampled_content = self.sample_content_by_index(full_text, index_info, field_names)
                    # Use first 2000 chars of sampled content as additional preview
                    document_preview = sampled_content[:2000] + "\n\n" + document_preview
        
        # Add patterns for each field we're looking for
        if field_names:
            for field in field_names:
                if field in self.FIELD_PATTERNS:
                    patterns.extend(self.FIELD_PATTERNS[field])
                
                # Add patterns from field descriptions if available
                if field_descriptions and field in field_descriptions:
                    desc = field_descriptions[field]
                    # Extract key phrases from description
                    if "followed by" in desc:
                        # e.g., "NCT followed by 8 digits"
                        key_phrase = desc.split("followed by")[0].strip()
                        if key_phrase:
                            patterns.append(rf'(?i){re.escape(key_phrase)}')
                    
                    # Extract parenthetical examples
                    import re as regex
                    examples = regex.findall(r'\(e\.g\.,\s*([^)]+)\)', desc)
                    for example in examples:
                        # Split by comma and add each as a pattern
                        for ex in example.split(','):
                            ex = ex.strip()
                            if ex and len(ex) < 50:  # Reasonable length
                                patterns.append(rf'(?i){re.escape(ex)}')
        else:
            # Use all field patterns
            for field_patterns in self.FIELD_PATTERNS.values():
                patterns.extend(field_patterns)
        
        # Add patterns from filename
        if filename:
            # NCT number in filename
            nct_match = re.search(r'NCT\d{8}', filename, re.IGNORECASE)
            if nct_match:
                patterns.append(nct_match.group(0))
            
            # Document type indicators
            if re.search(r'protocol', filename, re.IGNORECASE):
                patterns.extend([r'(?i)protocol', r'(?i)study.{0,10}protocol'])
            if re.search(r'sap', filename, re.IGNORECASE):
                patterns.extend([r'(?i)statistical.{0,20}plan', r'(?i)SAP'])
            if re.search(r'icf', filename, re.IGNORECASE):
                patterns.extend([r'(?i)informed.{0,10}consent', r'(?i)ICF'])
        
        # Analyze preview for section headers
        lines = document_preview.split('\n')[:50]  # First 50 lines
        for line in lines:
            line = line.strip()
            # Detect headers (lines ending with colon, all caps, or numbered sections)
            if line and (
                (line.endswith(':') and len(line) < 100) or
                (line.isupper() and len(line) < 100) or
                re.match(r'^\d+\.?\s+[A-Z]', line)
            ):
                # Add as literal pattern
                patterns.append(re.escape(line))
        
        # Remove duplicates
        seen = set()
        unique_patterns = []
        for pattern in patterns:
            if pattern not in seen:
                seen.add(pattern)
                unique_patterns.append(pattern)
        
        logger.info(f"Generated {len(unique_patterns)} keyword patterns")
        return unique_patterns
    
    def python_grep(self, text: str, patterns: List[str]) -> List[Dict[str, any]]:
        """
        Python implementation of grep to find pattern matches.
        
        Args:
            text: Full document text
            patterns: List of regex patterns to search for
            
        Returns:
            List of matches with line numbers and context
        """
        lines = text.split('\n')
        all_matches = []
        
        for pattern in patterns:
            try:
                # Compile pattern with appropriate flags
                flags = re.IGNORECASE if '(?i)' in pattern else 0
                if pattern.startswith('(?i)'):
                    pattern = pattern[4:]  # Remove (?i) as we use re.IGNORECASE
                
                regex = re.compile(pattern, flags)
                
                # Search through lines
                for i, line in enumerate(lines):
                    if regex.search(line):
                        # Use larger context for outcome/endpoint patterns
                        context_multiplier = 1
                        if any(keyword in pattern.lower() for keyword in ['outcome', 'endpoint', 'efficacy', 'objective']):
                            context_multiplier = 3  # Triple context for outcomes
                        
                        context_size = self.context_lines * context_multiplier
                        
                        all_matches.append({
                            'pattern': pattern,
                            'line_number': i,
                            'line_text': line.strip(),
                            'context_start': max(0, i - context_size),
                            'context_end': min(len(lines) - 1, i + context_size)
                        })
            except re.error as e:
                logger.warning(f"Invalid regex pattern '{pattern}': {e}")
                continue
        
        # Sort by line number
        all_matches.sort(key=lambda x: x['line_number'])
        return all_matches
    
    def create_dynamic_chunks(self, text: str, matches: List[Dict]) -> List[KeywordChunk]:
        """
        Create chunks around pattern matches with overlap handling.
        
        Args:
            text: Full document text
            matches: List of pattern matches from python_grep
            
        Returns:
            List of KeywordChunk objects
        """
        if not matches:
            return []
        
        lines = text.split('\n')
        chunks = []
        chunk_id = 0
        
        # Group overlapping matches
        grouped_matches = []
        current_group = [matches[0]]
        
        for match in matches[1:]:
            # Check if this match overlaps with current group
            if match['context_start'] <= current_group[-1]['context_end']:
                current_group.append(match)
            else:
                grouped_matches.append(current_group)
                current_group = [match]
        
        if current_group:
            grouped_matches.append(current_group)
        
        # Create chunks from grouped matches
        for group in grouped_matches:
            # Determine chunk boundaries
            start_line = min(m['context_start'] for m in group)
            end_line = max(m['context_end'] for m in group)
            
            # Limit chunk size
            if end_line - start_line > self.max_chunk_size:
                end_line = start_line + self.max_chunk_size
            
            # Extract chunk text
            chunk_lines = lines[start_line:end_line + 1]
            chunk_text = '\n'.join(chunk_lines)
            
            # Collect matched patterns
            matched_patterns = list(set(m['pattern'] for m in group))
            
            # Create chunk
            chunk = KeywordChunk(
                chunk_id=chunk_id,
                text=chunk_text,
                start_line=start_line,
                end_line=end_line,
                matched_patterns=matched_patterns,
                potential_fields=[],  # Will be filled by identify_chunk_fields
                confidence_scores={}
            )
            chunks.append(chunk)
            chunk_id += 1
        
        logger.info(f"Created {len(chunks)} keyword-based chunks")
        return chunks
    
    def identify_chunk_fields(self, chunk: KeywordChunk, field_names: List[str],
                             field_descriptions: Optional[Dict[str, str]] = None) -> KeywordChunk:
        """
        Use OpenAI to identify which fields are present in a chunk.
        
        Args:
            chunk: KeywordChunk to analyze
            field_names: List of field names to look for
            field_descriptions: Optional dictionary mapping field names to descriptions
            
        Returns:
            Updated chunk with identified fields
        """
        if not self.openai_client:
            # Fallback: use pattern matching to guess fields
            chunk.potential_fields = self._guess_fields_from_patterns(chunk.matched_patterns)
            return chunk
        
        # Prepare prompt
        # Build field info with descriptions
        field_info = []
        for field in field_names[:30]:  # Limit to 30 fields
            if field_descriptions and field in field_descriptions:
                field_info.append(f"{field}: {field_descriptions[field]}")
            else:
                field_info.append(field)
        
        prompt = f"""Analyze this text chunk from a clinical trial document and identify which fields it contains.

Target fields to look for (with descriptions):
{chr(10).join(field_info)}

Text chunk:
\"\"\"
{chunk.text[:3000]}  # Limit text length
\"\"\"

Return a JSON object with:
1. "fields": list of field names found in this chunk
2. "confidence": dictionary mapping each found field to confidence score (0-1)

Only include fields that have meaningful content in this chunk, not just mentions.
Focus on fields where the primary information is in this chunk.
Use the field descriptions to better understand what content belongs to each field.

IMPORTANT for outcome measures:
- Primary outcomes can also be called "primary endpoints", "main outcomes", or "principal endpoints"
- Secondary outcomes can also be called "secondary endpoints", "additional outcomes", or "exploratory endpoints"
- Look for lists of outcomes/endpoints even if they don't explicitly say "primary" or "secondary"
- Consider the section context to determine if outcomes are primary or secondary
- OFTEN documents have a single "Endpoints" or "Study Endpoints" section that lists BOTH primary and secondary
- If you see a section titled just "Endpoints" that contains a list, check if it mentions both types
- Look for numbered lists (1. Primary endpoint: ... 2. Secondary endpoints: ...)
- The presence of "endpoint" or "outcome" alone often indicates BOTH types are present

Example response:
{{
  "fields": ["primary_outcome_measures", "secondary_outcome_measures", "enrollment"],
  "confidence": {{
    "primary_outcome_measures": 0.9,
    "secondary_outcome_measures": 0.85,
    "enrollment": 0.7
  }}
}}"""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a clinical trial document analyzer. Identify which fields from a clinical trial are present in the given text chunk. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=500
            )
            
            # Parse response
            result = json.loads(response.choices[0].message.content)
            chunk.potential_fields = result.get('fields', [])
            chunk.confidence_scores = result.get('confidence', {})
            
        except Exception as e:
            logger.error(f"Error identifying chunk fields: {e}")
            # Fallback to pattern-based guessing
            chunk.potential_fields = self._guess_fields_from_patterns(chunk.matched_patterns)
        
        return chunk
    
    def _guess_fields_from_patterns(self, matched_patterns: List[str]) -> List[str]:
        """
        Guess which fields might be in a chunk based on matched patterns.
        
        Args:
            matched_patterns: List of regex patterns that matched
            
        Returns:
            List of potential field names
        """
        potential_fields = []
        
        # Check each pattern against known field patterns
        for pattern in matched_patterns:
            pattern_lower = pattern.lower()
            
            # Simple keyword matching
            if 'nct' in pattern_lower:
                potential_fields.append('nct_number')
            if 'title' in pattern_lower:
                potential_fields.append('study_title')
            if 'summary' in pattern_lower or 'synopsis' in pattern_lower:
                potential_fields.append('brief_summary')
            if 'condition' in pattern_lower or 'disease' in pattern_lower:
                potential_fields.append('conditions')
            if 'intervention' in pattern_lower or 'treatment' in pattern_lower:
                potential_fields.append('interventions')
            if 'primary' in pattern_lower and any(k in pattern_lower for k in ['outcome', 'endpoint', 'efficacy', 'objective', 'measure']):
                potential_fields.append('primary_outcome_measures')
            if 'main' in pattern_lower and any(k in pattern_lower for k in ['outcome', 'endpoint']):
                potential_fields.append('primary_outcome_measures')
            if 'principal' in pattern_lower and 'endpoint' in pattern_lower:
                potential_fields.append('primary_outcome_measures')
            if 'secondary' in pattern_lower and any(k in pattern_lower for k in ['outcome', 'endpoint', 'efficacy', 'objective', 'measure']):
                potential_fields.append('secondary_outcome_measures')
            if 'additional' in pattern_lower and any(k in pattern_lower for k in ['outcome', 'endpoint']):
                potential_fields.append('secondary_outcome_measures')
            if 'exploratory' in pattern_lower and any(k in pattern_lower for k in ['outcome', 'endpoint']):
                potential_fields.append('secondary_outcome_measures')
            # Broad endpoint/outcome patterns - these likely contain both primary and secondary
            if re.match(r'^\s*endpoints?\s*[:$]?', pattern_lower) or re.match(r'^\s*outcomes?\s*[:$]?', pattern_lower):
                potential_fields.extend(['primary_outcome_measures', 'secondary_outcome_measures'])
            elif any(k in pattern_lower for k in ['endpoint', 'outcome', 'efficacy']) and not any(k in pattern_lower for k in ['primary', 'secondary', 'main', 'additional']):
                # Generic endpoint/outcome mentions - could be either
                potential_fields.extend(['primary_outcome_measures', 'secondary_outcome_measures'])
            if 'sponsor' in pattern_lower:
                potential_fields.append('sponsor')
            if 'enrollment' in pattern_lower or 'sample size' in pattern_lower:
                potential_fields.append('enrollment')
            if 'eligibility' in pattern_lower or 'inclusion' in pattern_lower or 'exclusion' in pattern_lower:
                potential_fields.append('eligibility_criteria')
            if 'phase' in pattern_lower:
                potential_fields.append('phases')
            if 'design' in pattern_lower or 'randomized' in pattern_lower:
                potential_fields.append('study_design')
        
        # Remove duplicates
        return list(set(potential_fields))
    
    def chunk_document(self, text: str, filename: str = "", 
                      field_names: Optional[List[str]] = None,
                      field_descriptions: Optional[Dict[str, str]] = None,
                      use_index_context: bool = True) -> List[KeywordChunk]:
        """
        Main method to chunk a document using keyword-based approach.
        
        Args:
            text: Full document text
            filename: Name of the file being processed
            field_names: List of field names we're trying to extract
            field_descriptions: Optional dictionary mapping field names to descriptions
            use_index_context: Whether to detect and use document index/TOC
            
        Returns:
            List of KeywordChunk objects
        """
        # Get document preview (first 2000 chars)
        preview = text[:2000]
        
        # Generate keywords, optionally with index context
        if use_index_context:
            patterns = self.generate_keywords(preview, filename, field_names, field_descriptions, full_text=text)
        else:
            patterns = self.generate_keywords(preview, filename, field_names, field_descriptions)
        
        # Find matches
        matches = self.python_grep(text, patterns)
        
        if not matches:
            logger.warning("No keyword matches found, creating single chunk")
            # Create single chunk from entire document
            chunk = KeywordChunk(
                chunk_id=0,
                text=text[:10000],  # Limit size
                start_line=0,
                end_line=min(100, len(text.split('\n'))),
                matched_patterns=[],
                potential_fields=field_names or [],
                confidence_scores={}
            )
            return [chunk]
        
        # Create chunks
        chunks = self.create_dynamic_chunks(text, matches)
        
        # Identify fields in each chunk
        if field_names:
            for i, chunk in enumerate(chunks):
                logger.info(f"Identifying fields in chunk {i+1}/{len(chunks)}")
                self.identify_chunk_fields(chunk, field_names, field_descriptions)
        
        return chunks
    
    def get_chunk_summary(self, chunks: List[KeywordChunk]) -> Dict:
        """
        Get summary statistics about chunks.
        
        Args:
            chunks: List of keyword chunks
            
        Returns:
            Dictionary with summary statistics
        """
        if not chunks:
            return {
                'total_chunks': 0,
                'avg_chunk_lines': 0,
                'total_patterns_matched': 0,
                'fields_coverage': {}
            }
        
        # Field coverage
        field_coverage = {}
        for chunk in chunks:
            for field in chunk.potential_fields:
                if field not in field_coverage:
                    field_coverage[field] = []
                field_coverage[field].append(chunk.chunk_id)
        
        return {
            'total_chunks': len(chunks),
            'avg_chunk_lines': sum(c.end_line - c.start_line + 1 for c in chunks) // len(chunks),
            'total_patterns_matched': sum(len(c.matched_patterns) for c in chunks),
            'fields_coverage': field_coverage,
            'chunks_with_fields': sum(1 for c in chunks if c.potential_fields)
        }
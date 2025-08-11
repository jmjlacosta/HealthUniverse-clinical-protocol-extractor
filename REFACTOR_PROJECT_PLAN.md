# Cancer Summarization Tool - Refactor Project Plan

## Project Overview

The Cancer Summarization Tool is being developed for Duke University and designed to be deployed on Health Universe. It currently extracts and analyzes clinical trial data from PDF documents (Protocol, SAP, ICF) and compares them with ClinicalTrials.gov data. The tool is evolving into a comprehensive cancer patient data summarization system with temporal analysis capabilities.

## Current State

### Existing Architecture

1. **Streamlit UI** (Temporary)
   - Multi-file PDF upload
   - Real-time extraction progress
   - Job history management
   - Export capabilities (JSON, CSV, Markdown)

2. **Two Extraction Pipelines**
   - **Legacy Pipeline**: Basic extraction with AI-powered outcome extraction
   - **Enhanced Pipeline**: GPT-4 powered extraction with CT.gov comparison

3. **Core Components**
   - PDF text extraction (PyPDF2, pdfplumber, docling)
   - Intelligent text chunking
   - Field extraction (30+ standardized fields)
   - Semantic field comparison
   - Multi-document merging

## Proposed Architecture Integration

### New Agent Integration Strategy

The three new agents should be integrated as a separate pipeline layer focused on temporal and encounter-based analysis:

#### 1. **TemporalTaggingAgent**
- **Purpose**: Distinguish between encounter dates, referenced dates, and report dates
- **Integration Point**: Post-extraction processing layer
- **Dependencies**: Requires extracted date fields from existing pipelines
- **Output**: Enriched temporal metadata for each extracted date

#### 2. **EncounterGroupingAgent**
- **Purpose**: Group medical content by clinical encounters
- **Integration Point**: Document organization layer
- **Dependencies**: TemporalTaggingAgent output, extracted medical events
- **Output**: Encounter-based document structure

#### 3. **ReconciliationAgent**
- **Purpose**: Deduplicate information and identify carry-forward content
- **Integration Point**: Final processing layer before output
- **Dependencies**: All extracted data and encounter groupings
- **Output**: Clean, deduplicated patient timeline

### Recommended Architecture

```
Input Documents
      ↓
[Existing Extraction Pipeline]
      ↓
[Temporal Analysis Layer] ← NEW
   - TemporalTaggingAgent
   - EncounterGroupingAgent
   - ReconciliationAgent
      ↓
[A2A Orchestration Layer]
      ↓
[Output: Cancer Patient Summary]
```

## Migration to A2A Architecture

### Phase 1: Agent Modularization
1. Extract existing pipelines into standalone agents
2. Implement the three new temporal agents as separate services
3. Create agent interfaces using Google ADK

### Phase 2: Gemini Integration
1. Initial implementation with Gemini as primary LLM
2. Maintain OpenAI as fallback for specialized tasks
3. Implement agent communication protocols

### Phase 3: Multi-LLM System
1. Add support for multiple LLM providers
2. Implement automatic failover to avoid downtime
3. Load balancing across models based on task type

### Phase 4: Health Universe Integration
1. Replace Streamlit UI with Health Universe interfaces:
   - **Explore**: Batch processing table view for multiple patients
   - **Navigator**: Interactive chat UI for individual patient analysis
2. Expose all functionality via REST API
3. Implement batch processing capabilities

## Technical Considerations

### For New Temporal Agents

1. **Standalone vs Integrated**
   - Recommendation: Build as standalone microservices initially
   - Can be integrated into main pipeline after validation
   - Allows independent scaling and updates

2. **Data Flow**
   - Input: Extracted clinical trial data (JSON)
   - Processing: Temporal analysis and grouping
   - Output: Enhanced patient timeline with encounter structure

3. **Performance**
   - Temporal analysis can be computationally intensive
   - Consider caching strategies for repeated analysis
   - Parallel processing for multiple documents

## Implementation Priorities

### Immediate (Current Sprint)
1. Complete PR #12 (filename context improvements)
2. Prototype integration of temporal agents
3. Define agent interfaces for A2A

### Short Term (1-2 months)
1. Implement Progressive Document Parser Service (#14)
2. Design hallucination prevention system (#13)
3. Build caching layer (#10)
4. Integrate temporal agents into pipeline

### Medium Term (3-6 months)
1. Complete A2A architecture migration
2. Implement Gemini integration
3. Deploy to Health Universe with new UI
4. Enable batch processing

### Long Term (6+ months)
1. Multi-LLM system implementation
2. Advanced temporal reasoning capabilities
3. Real-time collaboration features
4. ML-based quality improvements

## Success Metrics

1. **Accuracy**: >95% accuracy in date classification
2. **Deduplication**: >90% reduction in redundant information
3. **Performance**: <2 minutes per patient summary
4. **Scalability**: Support 100+ concurrent batch jobs
5. **Reliability**: 99.9% uptime with multi-LLM failover

## Risk Mitigation

1. **Temporal Analysis Complexity**
   - Start with simple date patterns
   - Gradually increase sophistication
   - Maintain manual review options

2. **Integration Challenges**
   - Build adapters for existing pipeline
   - Extensive testing with real data
   - Phased rollout strategy

3. **Performance at Scale**
   - Implement robust caching
   - Optimize agent communication
   - Consider GPU acceleration for NLP tasks

## Next Steps

1. Review and approve this refactor plan
2. Create detailed technical specifications for temporal agents
3. Set up development environment for A2A architecture
4. Begin prototype implementation of TemporalTaggingAgent
5. Schedule design review with Duke team
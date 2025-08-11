"""
Enhanced Streamlit UI for Clinical Trial Extraction with Comparison
"""
import streamlit as st
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
import os
from typing import List, Dict, Any
import uuid
from pipeline_adapter import PipelineAdapter, ExtractionJob
from incremental_extractor.field_equivalence_checker import FieldEquivalenceChecker

# Page config
st.set_page_config(
    page_title="Clinical Protocol Extractor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'jobs' not in st.session_state:
    st.session_state.jobs = {}
if 'current_job_id' not in st.session_state:
    st.session_state.current_job_id = None

# Initialize pipeline adapter
@st.cache_resource
def get_pipeline_adapter():
    return PipelineAdapter()

def create_progress_placeholder():
    """Create a placeholder for progress updates"""
    progress_container = st.container()
    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()
    return progress_bar, status_text

def update_progress(progress_bar, status_text, progress: float, message: str):
    """Update progress indicators"""
    progress_bar.progress(int(progress))
    status_text.text(message)

def render_comparison_metrics(stats: Dict[str, Any], has_ctgov_data: bool = True, confidence_scores: List[float] = None):
    """Render comparison metrics"""
    # Main metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Extraction Coverage",
            f"{stats.get('extraction_rate', '0%')}",
            help="Percentage of protocol fields successfully extracted from uploaded documents"
        )
    
    with col2:
        # Calculate agreement rate from confidence scores if provided
        if has_ctgov_data and confidence_scores:
            # Filter out None values and calculate average
            valid_scores = [s for s in confidence_scores if s is not None]
            if valid_scores:
                agreement_rate = sum(valid_scores) / len(valid_scores)
                agreement_text = f"{agreement_rate:.1f}%"
            else:
                agreement_text = "N/A"
        elif has_ctgov_data and stats.get('match_rate') is not None:
            agreement_text = f"{stats.get('match_rate', 0):.1f}%"
        else:
            agreement_text = "N/A"
        
        st.metric(
            "Agreement Rate",
            agreement_text,
            help="Average confidence of field matches between extraction and CT.gov data. N/A when no CT.gov data available."
        )
    
    with col3:
        st.metric(
            "Fields Compared",
            stats.get('total_fields', 0),
            delta=f"{stats.get('extracted_fields', 0)} extracted",
            help="Total number of protocol fields analyzed across both sources"
        )
    
    with col4:
        # Calculate average confidence
        avg_confidence = stats.get('average_confidence')
        confidence_dist = stats.get('confidence_distribution', {})
        total_conf = sum(confidence_dist.values())
        
        if avg_confidence is not None:
            # If we have average confidence, use it
            conf_text = f"{int(avg_confidence * 100)}%"
        elif total_conf > 0:
            # Otherwise calculate from distribution
            high_pct = (confidence_dist.get('high', 0) / total_conf) * 100
            conf_text = f"{high_pct:.0f}%"
        else:
            # No confidence data available
            conf_text = "N/A"
        
        st.metric(
            "Extraction Confidence",
            conf_text,
            help="Average confidence score of extracted fields from documents"
        )
    
    # Field Overlap Statistics
    st.subheader("Field Overlap Analysis")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # Always show extracted only value if we have extraction data
        if has_ctgov_data:
            extracted_only_value = stats.get('unique_extractions', 0)
        else:
            # When no CT.gov data, all extracted fields are "extracted only"
            extracted_only_value = stats.get('extracted_fields', 0)
        st.metric(
            "Extracted Only",
            extracted_only_value,
            help="Fields found only in the extracted data, not in CT.gov"
        )
    
    with col2:
        if has_ctgov_data:
            ctgov_only_value = stats.get('ctgov_only_fields', 0)
        else:
            ctgov_only_value = "N/A"
        st.metric(
            "CT.gov Only",
            ctgov_only_value,
            help="Fields found only in CT.gov data, not in extraction"
        )
    
    with col3:
        if has_ctgov_data:
            both_sources = stats.get('both_sources_count', stats.get('matched_fields', 0) + stats.get('mismatched_fields', 0))
        else:
            # No CT.gov data means no fields in both sources
            both_sources = 0
        st.metric(
            "Both Sources",
            both_sources,
            help="Fields found in both extraction and CT.gov (regardless of match status)"
        )
    
    with col4:
        if has_ctgov_data:
            combined_total = stats.get('combined_total', 
                stats.get('unique_extractions', 0) + 
                stats.get('ctgov_only_fields', 0) + 
                stats.get('both_sources_count', stats.get('matched_fields', 0) + stats.get('mismatched_fields', 0)))
        else:
            # Without CT.gov data, combined total is just the extracted fields
            combined_total = stats.get('extracted_fields', 0)
        st.metric(
            "Combined Coverage",
            combined_total,
            help="Total unique fields found across both sources"
        )

def render_field_comparison(unified_data: Dict[str, Any], ctgov_data: Dict[str, Any]):
    """Render detailed field comparison"""
    if 'fields' not in unified_data:
        st.warning("No field data available for comparison")
        return
    
    # Check if CT.gov data is available
    if not ctgov_data:
        st.info("ℹ️ No CT.gov data available. Showing extracted fields with empty comparison columns.")
    
    # Initialize field equivalence checker
    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    equivalence_checker = FieldEquivalenceChecker(api_key) if api_key else None
    
    # Prepare comparison data
    comparison_data = []
    
    field_mapping = {
        'nct_number': 'NCT Number',
        'study_title': 'Study Title',
        'study_url': 'Study URL',
        'acronym': 'Acronym',
        'study_status': 'Study Status',
        'brief_summary': 'Brief Summary',
        'study_results': 'Study Results',
        'conditions': 'Conditions',
        'interventions': 'Interventions',
        'primary_outcome_measures': 'Primary Outcome Measures',
        'secondary_outcome_measures': 'Secondary Outcome Measures',
        'other_outcome_measures': 'Other Outcome Measures',
        'sponsor': 'Sponsor',
        'collaborators': 'Collaborators',
        'sex': 'Sex',
        'age': 'Age',
        'phases': 'Phases',
        'enrollment': 'Enrollment',
        'funder_type': 'Funder Type',
        'study_type': 'Study Type',
        'study_design': 'Study Design',
        'other_ids': 'Other IDs',
        'start_date': 'Start Date',
        'primary_completion_date': 'Primary Completion Date',
        'completion_date': 'Completion Date',
        'first_posted': 'First Posted',
        'results_first_posted': 'Results First Posted',
        'last_update_posted': 'Last Update Posted',
        'locations': 'Locations',
        'study_documents': 'Study Documents'
    }
    
    for field_name, field_data in unified_data['fields'].items():
        extracted_value = field_data.get('value', '')
        source_doc = field_data.get('source_document', 'N/A')
        extraction_confidence = field_data.get('confidence')
        
        # Get CT.gov value
        ctgov_field = field_mapping.get(field_name, field_name)
        ctgov_value = ctgov_data.get(ctgov_field, '') if ctgov_data else ''
        
        # Determine match status
        confidence = None
        explanation = ""
        
        if not ctgov_data:
            # No CT.gov data available
            if extracted_value:
                status = 'N/A'
                status_color = ''
            else:
                status = 'Not Found'
                status_color = '🔴'
        elif not extracted_value:
            status = 'Not Found'
            status_color = '🔴'
        elif not ctgov_value:
            status = 'Unique'
            status_color = '🟡'
        else:
            # Both values exist - use ChatGPT comparison if available
            if equivalence_checker:
                equivalence_result = equivalence_checker.check_equivalence(
                    field_name, extracted_value, ctgov_value
                )
                
                if equivalence_result:
                    # Use ChatGPT result
                    if equivalence_result.match_status == "MATCH":
                        status = 'Match'
                        status_color = '🟢'
                    elif equivalence_result.match_status == "PARTIAL_MATCH":
                        status = 'Partial Match'
                        status_color = '🟡'
                    else:
                        status = 'Mismatch'
                        status_color = '🟠'
                    
                    confidence = equivalence_result.confidence
                    explanation = equivalence_result.explanation
                else:
                    # Fallback to simple comparison
                    if str(extracted_value).lower().strip() == str(ctgov_value).lower().strip():
                        status = 'Match'
                        status_color = '🟢'
                        confidence = 100
                        explanation = "Exact text match"
                    else:
                        status = 'Mismatch'
                        status_color = '🟠'
            else:
                # No API key - use simple comparison
                if str(extracted_value).lower().strip() == str(ctgov_value).lower().strip():
                    status = 'Match'
                    status_color = '🟢'
                else:
                    status = 'Mismatch'
                    status_color = '🟠'
        
        # Build status string without confidence
        status_str = f"{status_color} {status}"
        
        # Format match confidence
        match_conf_str = ""
        if confidence is not None:
            match_conf_str = f"{confidence}%"
        elif not ctgov_data:
            match_conf_str = "N/A"
        
        # Format extraction confidence
        extraction_conf_str = ""
        if extraction_confidence is not None:
            extraction_conf_str = f"{int(extraction_confidence * 100)}%"
        elif extracted_value:  # If there's a value but no confidence
            # Use status as fallback
            status_val = field_data.get('status', '')
            if status_val == 'complete':
                extraction_conf_str = "High"
            elif status_val == 'partial':
                extraction_conf_str = "Medium"
            else:
                extraction_conf_str = "Low"
        
        comparison_data.append({
            'Field': field_name,
            'Status': status_str,
            'Extraction Confidence': extraction_conf_str,
            'Extracted': str(extracted_value) if extracted_value else 'Not Found',
            'CT.gov': str(ctgov_value) if ctgov_value else ('N/A' if not ctgov_data else ''),
            'Source': source_doc,
            'Match Confidence': match_conf_str,
            'Explanation': explanation
        })
    
    # Display as dataframe
    df = pd.DataFrame(comparison_data)
    
    # Display table with column configuration
    column_config = {
        'Field': st.column_config.TextColumn('Field', width='medium'),
        'Status': st.column_config.TextColumn('Status', width='medium'),
        'Extraction Confidence': st.column_config.TextColumn('Extraction Confidence', width='medium'),
        'Extracted': st.column_config.TextColumn('Extracted', width='large'),
        'CT.gov': st.column_config.TextColumn('CT.gov', width='large'),
        'Source': st.column_config.TextColumn('Source', width='medium'),
        'Match Confidence': st.column_config.TextColumn('Match Confidence', width='medium'),
        'Explanation': st.column_config.TextColumn('Match Details', width='medium')
    }
    
    st.dataframe(
        df,
        column_config=column_config,
        use_container_width=True,
        height=400,
        hide_index=True
    )
    
    # Prepare clean data for CSV download (just remove emojis)
    df_download = df.copy()
    
    # Clean status column by removing emojis
    df_download['Status'] = df_download['Status'].apply(lambda x: x.replace('🟢', '').replace('🟡', '').replace('🟠', '').replace('🔴', '').strip())
    
    csv = df_download.to_csv(index=False)
    
    st.download_button(
        "Download Comparison CSV",
        data=csv,
        file_name=f"comparison_{unified_data.get('nct_number', 'unknown').replace('TEMP_', 'NoNCT_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

def collect_comparison_confidence_scores(unified_data: Dict[str, Any], ctgov_data: Dict[str, Any]) -> List[float]:
    """Collect confidence scores from field comparisons"""
    if not ctgov_data or 'fields' not in unified_data:
        return []
    
    confidence_scores = []
    
    # Initialize field equivalence checker
    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    equivalence_checker = FieldEquivalenceChecker(api_key) if api_key else None
    
    field_mapping = {
        'nct_number': 'NCT Number',
        'study_title': 'Study Title',
        'study_url': 'Study URL',
        'acronym': 'Acronym',
        'study_status': 'Study Status',
        'brief_summary': 'Brief Summary',
        'study_results': 'Study Results',
        'conditions': 'Conditions',
        'interventions': 'Interventions',
        'primary_outcome_measures': 'Primary Outcome Measures',
        'secondary_outcome_measures': 'Secondary Outcome Measures',
        'other_outcome_measures': 'Other Outcome Measures',
        'sponsor': 'Sponsor',
        'collaborators': 'Collaborators',
        'sex': 'Sex',
        'age': 'Age',
        'phases': 'Phases',
        'enrollment': 'Enrollment',
        'funder_type': 'Funder Type',
        'study_type': 'Study Type',
        'study_design': 'Study Design',
        'other_ids': 'Other IDs',
        'start_date': 'Start Date',
        'primary_completion_date': 'Primary Completion Date',
        'completion_date': 'Completion Date',
        'first_posted': 'First Posted',
        'results_first_posted': 'Results First Posted',
        'last_update_posted': 'Last Update Posted',
        'locations': 'Locations',
        'study_documents': 'Study Documents'
    }
    
    for field_name, field_data in unified_data['fields'].items():
        extracted_value = field_data.get('value', '')
        ctgov_field = field_mapping.get(field_name, field_name)
        ctgov_value = ctgov_data.get(ctgov_field, '')
        
        # Only calculate confidence if both values exist
        if extracted_value and ctgov_value:
            if equivalence_checker:
                equivalence_result = equivalence_checker.check_equivalence(
                    field_name, extracted_value, ctgov_value
                )
                if equivalence_result and equivalence_result.confidence is not None:
                    confidence_scores.append(equivalence_result.confidence)
                else:
                    # Fallback to simple comparison
                    if str(extracted_value).lower().strip() == str(ctgov_value).lower().strip():
                        confidence_scores.append(100)
                    else:
                        confidence_scores.append(0)
            else:
                # No API key - use simple comparison
                if str(extracted_value).lower().strip() == str(ctgov_value).lower().strip():
                    confidence_scores.append(100)
                else:
                    confidence_scores.append(0)
    
    return confidence_scores

def render_document_contributions(stats: Dict[str, Any]):
    """Render document contribution summary"""
    by_doc = stats.get('by_document', {})
    
    if by_doc:
        st.subheader("Field Contributions by Document Type")
        st.caption("This section shows how many fields were successfully extracted from each type of document (Protocol, SAP, ICF). It helps identify which documents are most valuable for data extraction.")
        
        cols = st.columns(len(by_doc))
        for idx, (doc_type, count) in enumerate(by_doc.items()):
            percentage = (count / sum(by_doc.values())) * 100 if sum(by_doc.values()) > 0 else 0
            with cols[idx]:
                st.metric(doc_type, f"{count} fields", f"{percentage:.1f}%")

def main():
    st.title("🔬 Clinical Protocol Extractor")
    st.markdown("Extract and compare clinical trial data from PDFs with CT.gov")
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        # API Key is provided by HealthUniverse system
        api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
        if api_key:
            st.success("✅ API Key detected")
            os.environ["OPENAI_API_KEY"] = api_key
        else:
            st.warning("⚠️ No API key detected")
        
        # Pipeline selection
        pipeline_type = st.radio(
            "Extraction Pipeline",
            ["enhanced", "keyword", "legacy"],
            format_func=lambda x: {
                "enhanced": "Enhanced (default - with CT.gov comparison)",
                "keyword": "Keyword-based (experimental - dynamic chunking)",
                "legacy": "Legacy (basic extraction)"
            }.get(x, x),
            help="Enhanced pipeline is recommended. Keyword pipeline uses dynamic chunking. Both require OpenAI API key."
        )
        
        # NCT Number input
        nct_number = st.text_input(
            "NCT Number",
            placeholder="NCT12345678",
            help="Will be auto-detected from filename if not provided"
        )
        
        st.divider()
        
        # Job history
        st.header("Extraction History")
        if st.session_state.jobs:
            for job_id, job in st.session_state.jobs.items():
                status_icon = {
                    'pending': '⏳',
                    'running': '🔄',
                    'completed': '✅',
                    'failed': '❌'
                }.get(job.status, '❓')
                
                # Display friendly name for temporary IDs
                display_name = job.nct_number
                if job.nct_number.startswith("TEMP_"):
                    # Extract filename from temporary ID
                    parts = job.nct_number.split('_', 3)
                    if len(parts) >= 4:
                        display_name = f"No NCT - {parts[3]}..."
                    else:
                        display_name = "No NCT Number"
                
                if st.button(f"{status_icon} {display_name} ({len(job.pdf_files)} files)", key=job_id):
                    st.session_state.current_job_id = job_id
    
    # Main content
    uploaded_files = st.file_uploader(
        "Upload Clinical Trial PDFs",
        type="pdf",
        accept_multiple_files=True,
        help="Upload one or more PDFs (Protocol, SAP, ICF)"
    )
    
    if uploaded_files:
        st.info(f"📄 {len(uploaded_files)} file(s) uploaded")
        
        # Display uploaded files
        file_info = []
        adapter = get_pipeline_adapter()
        
        for file in uploaded_files:
            detected_nct = adapter.extract_nct_number(file.name)
            doc_type = adapter.determine_doc_type(file.name)
            
            file_info.append({
                'Filename': file.name,
                'Size': f"{file.size / 1024:.1f} KB",
                'NCT Number': detected_nct or nct_number or 'Unknown',
                'Document Type': doc_type
            })
        
        df_files = pd.DataFrame(file_info)
        st.dataframe(df_files, use_container_width=True, hide_index=True)
        
        # Extract button
        if st.button("🚀 Start Extraction", type="primary"):
            # Validate inputs
            if pipeline_type in ["enhanced", "keyword"] and not api_key:
                st.error(f"OpenAI API key is required for {pipeline_type} extraction")
                return
            
            # Determine NCT number
            final_nct = nct_number
            if not final_nct:
                # Try to get from first file
                for info in file_info:
                    if info['NCT Number'] != 'Unknown':
                        final_nct = info['NCT Number']
                        break
            
            if not final_nct:
                st.warning("⚠️ No NCT number provided. CT.gov comparison will be unavailable. We will assume all uploaded files belong to the same clinical trial.")
                # Generate temporary ID using timestamp and filename
                from datetime import datetime
                first_file = uploaded_files[0].name
                safe_filename = ''.join(c for c in first_file[:8] if c.isalnum() or c in '._-')
                final_nct = f"TEMP_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_filename}"
            
            # Create job
            job_id = str(uuid.uuid4())
            pdf_files = []
            
            for file, info in zip(uploaded_files, file_info):
                pdf_bytes = file.read()
                doc_type = info['Document Type']
                pdf_files.append((file.name, pdf_bytes, doc_type))
            
            job = ExtractionJob(
                job_id=job_id,
                nct_number=final_nct,
                pdf_files=pdf_files,
                pipeline_type=pipeline_type
            )
            
            st.session_state.jobs[job_id] = job
            st.session_state.current_job_id = job_id
            
            # Run extraction with progress
            progress_bar, status_text = create_progress_placeholder()
            
            def progress_callback(progress: float, message: str):
                update_progress(progress_bar, status_text, progress, message)
            
            # Process job
            adapter = get_pipeline_adapter()
            job = adapter.process_job(job, progress_callback)
            
            # Update in session state
            st.session_state.jobs[job_id] = job
            
            # Show results
            if job.status == 'completed':
                st.success("✅ Extraction completed successfully!")
                st.rerun()
            else:
                st.error(f"❌ Extraction failed: {job.error}")
    
    # Display results for current job
    if st.session_state.current_job_id:
        job = st.session_state.jobs.get(st.session_state.current_job_id)
        
        if job and job.status == 'completed':
            st.divider()
            # Display friendly header for results
            if job.nct_number.startswith("TEMP_"):
                # Extract filename from temporary ID for display
                parts = job.nct_number.split('_', 3)
                if len(parts) >= 4:
                    display_name = f"Results: {parts[3]} (No NCT)"
                else:
                    display_name = "Results: No NCT Number"
            else:
                display_name = f"Results: {job.nct_number}"
            
            # Ensure NCT field exists in unified data even if not extracted
            if job.pipeline_type in ['enhanced', 'keyword'] and 'unified_data' in job.results:
                unified_data = job.results['unified_data']
                if 'fields' in unified_data and 'nct_number' not in unified_data['fields']:
                    # Add NCT field if missing
                    if job.nct_number and not job.nct_number.startswith("TEMP_"):
                        # We have an NCT from filename/UI that should be in fields
                        unified_data['fields']['nct_number'] = {
                            'value': job.nct_number,
                            'source_document': 'Filename/UI',
                            'confidence': 1.0
                        }
                    else:
                        # No NCT available
                        unified_data['fields']['nct_number'] = {
                            'value': None,
                            'source_document': 'NOT_FOUND',
                            'confidence': None
                        }
            
            st.header(display_name)
            
            if job.pipeline_type in ['enhanced', 'keyword']:
                # Enhanced/Keyword pipeline results
                if 'unified_data' in job.results:
                    # Success case
                    unified_data = job.results['unified_data']
                    ctgov_data = job.results.get('ctgov_data', {})
                
                    
                    # Show pipeline type
                    pipeline_label = "Keyword-based (experimental)" if job.pipeline_type == 'keyword' else "Enhanced"
                    st.caption(f"Pipeline: {pipeline_label}")
                    
                    # Tabs for different views
                    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔍 Field Comparison", "📈 Statistics", "📄 Reports"])
                
                    with tab1:
                        # Add explanatory text based on CT.gov availability
                        if not ctgov_data:
                            st.info("📊 Extraction Summary: No CT.gov data available for comparison. Showing extraction statistics only.")
                        else:
                            st.info("📊 Comparison Summary: This analysis compares PDF extractions with CT.gov data. Both sources may contain errors or omissions. Discrepancies should be reviewed by a human expert.")
                        
                        # Show metrics
                        adapter = get_pipeline_adapter()
                        stats = adapter.get_comparison_stats(unified_data, ctgov_data)
                        
                        # Collect confidence scores for agreement rate
                        confidence_scores = collect_comparison_confidence_scores(unified_data, ctgov_data)
                        
                        render_comparison_metrics(stats, has_ctgov_data=bool(ctgov_data), confidence_scores=confidence_scores)
                        
                        # Document contributions
                        render_document_contributions(stats)
                
                    with tab2:
                        # Detailed field comparison
                        render_field_comparison(unified_data, ctgov_data)
                
                    with tab3:
                        # Statistics and insights
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("Extraction Statistics")
                            st.json(unified_data.get('statistics', {}))
                        
                        with col2:
                            st.subheader("Source Documents")
                            for doc in unified_data.get('source_documents', []):
                                st.write(f"• {doc}")
                
                    with tab4:
                        # Reports and downloads
                        st.subheader("Generated Reports")
                        
                        # Report path
                        report_path = job.results.get('report_path')
                        if report_path and Path(report_path).exists():
                            with open(report_path, 'r') as f:
                                report_content = f.read()
                            
                            st.download_button(
                                "📄 Download Full Report (Markdown)",
                                data=report_content,
                                file_name=f"{job.nct_number.replace('TEMP_', 'NoNCT_')}_report.md",
                                mime="text/markdown"
                            )
                            
                            # Show preview
                            with st.expander("Report Preview"):
                                st.markdown(report_content[:2000] + "..." if len(report_content) > 2000 else report_content)
                        
                        # JSON download
                        st.download_button(
                            "📋 Download Extraction Data (JSON)",
                            data=json.dumps(unified_data, indent=2),
                            file_name=f"{job.nct_number.replace('TEMP_', 'NoNCT_')}_extraction.json",
                            mime="application/json"
                        )
                else:
                    # Failure case for enhanced/keyword pipeline
                    st.error(f"Extraction failed: {job.results.get('error', 'Unknown error')}")
                    if 'error' in job.results:
                        with st.expander("Error Details"):
                            st.code(job.results['error'])
            
            else:
                # Legacy pipeline results
                st.subheader("Extraction Results")
                
                for filename, result in job.results.items():
                    with st.expander(f"📄 {filename}"):
                        # Check if result is a dictionary
                        if isinstance(result, dict) and result.get('status') == 'success':
                            extraction = result['extraction']
                            
                            # Display key fields
                            col1, col2 = st.columns(2)
                            with col1:
                                st.write("**Brief Title:**", extraction.get('brief_title', 'N/A'))
                                st.write("**Conditions:**", extraction.get('conditions', 'N/A'))
                                st.write("**Sponsor:**", extraction.get('sponsor', 'N/A'))
                            
                            with col2:
                                st.write("**Study Type:**", extraction.get('study_type', 'N/A'))
                                st.write("**Phase:**", extraction.get('phase', 'N/A'))
                                st.write("**Enrollment:**", extraction.get('enrollment', 'N/A'))
                            
                            # Full JSON
                            st.json(extraction, expanded=False)
                            
                            # Download
                            st.download_button(
                                f"Download {filename} JSON",
                                data=json.dumps(extraction, indent=2),
                                file_name=f"{Path(filename).stem}_extraction.json",
                                mime="application/json",
                                key=f"download_{filename}"
                            )
                        elif isinstance(result, dict) and result.get('status') == 'failed':
                            st.error(f"Extraction failed: {result.get('error', 'Unknown error')}")
                        else:
                            st.error(f"Unexpected result format: {type(result).__name__}")

if __name__ == "__main__":
    main()
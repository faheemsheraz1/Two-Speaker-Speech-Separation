# Two Speaker Speech Separation Submission Package

This folder collects the submission-facing materials for the Programming for AI project. The final source snapshot is in source_code; it preserves the same relative model, template, and static paths as the project root.

## Files in this folder

| Item | Location | Purpose |
| --- | --- | --- |
| Project report | Project_Report_Two_Speaker_Speech_Separation.pdf | Final report for submission. |
| Editable report source | Project_Report_Two_Speaker_Speech_Separation.html | Browser-editable source used to generate the PDF. |
| Editable Word report | Project_Report_Two_Speaker_Speech_Separation.docx | Fully editable Word version of the finalized report. |
| Presentation | Two_Speaker_Speech_Separation_Presentation.pptx | Presentation slides. |
| Dataset and paper guide | Dataset_and_Paper_Access.md | Research paper DOI, official data link, and download or generation instructions. |
| Benchmark evidence | benchmark_results/ | Measured pilot CSV, JSON, WAV output paths, metadata, and listening template. |
| Final source snapshot | source_code/ | Complete final implementation, requirements, tests, and run instructions. |
| Submission archive | Two_Speaker_Speech_Separation_Submission.zip | Upload-ready archive with the report, slides, source snapshot, access guide, and numerical benchmark evidence. |

## Source code

The source_code folder contains these final implementation files and folders:

    FastSpeakerSeparation.py
    NASSpeakerSeparation.py
    TwoSpkrSegmentation.py
    MossFormer2SpeakerSeparation.py
    comparison_benchmark.py
    nass_inference.py
    web_interface.py
    templates/
    static/
    requirements.txt
    requirements-nass.txt
    setup_sepformer.py
    setup_nass.ps1
    .gitignore
    README.md
    test_comparison_benchmark.py
    test_fast_separation.py
    test_web_interface.py

The model caches, virtual environments, generated web results, and raw audio are intentionally excluded. The included README explains how to prepare the environments and obtain required checkpoints.

## Final pre-submission check

1. Open the report PDF and presentation once on the submission computer.
2. Complete benchmark_results/listening_check_template.csv with genuine listening notes if a formal listening check is required.
3. Submit public data links rather than personal microphone recordings.
4. Submit the report, slide deck, source code, README, paper DOI or link, and dataset guide together.


# Real-Time Presentation Practice Assistant

A desktop application for university students who want to practise presentations and review their speaking habits. The app captures microphone audio continuously, performs **local speech recognition** with Faster-Whisper, displays partial/updated transcription while the user is speaking, and reports basic speaking statistics after a session.

> **Course:** COMP6822001 — Speech Recognition Final Project (2026/2027)  
> **Project status:** Development build. Core application, offline unit tests, and the documented ASR experiments are included. Formal testing with at least five target users and final report completion are still pending.

## Main features

- Continuous microphone input with WebRTC VAD.
- Local ASR inference using Faster-Whisper; no external speech-recognition API is used.
- Partial transcription updates while speaking, followed by finalised segments.
- Selectable Whisper model (`tiny`, `base`, `small`) and language (Indonesian, English, or auto-detect).
- Speaking statistics: estimated words per minute, detected filler words, and long pauses.
- Partial latency and real-time-factor (RTF) information.
- Session output saved locally as transcript (`.txt`), summary (`_summary.json`), and event log (`_events.jsonl`).
- Automated unit tests for core engine, session, evaluation, analysis, and live-feedback logic.

## Project structure

```text
speech_rt/
├── app.py
├── asr_engine.py
├── analysis.py
├── live_feedback.py
├── ui_theme.py
├── session.py
├── evaluate.py
├── live_cli.py
├── record.py
├── snr.py
├── data/                  # Reference transcripts; add local WAV recordings here
├── results/
│   ├── final_baseline/    # Selected baseline outputs
│   ├── noise_experiment/  # Selected background-noise experiment outputs
│   ├── history/           # Earlier runs and the prompt test
│   └── final_results.csv
├── tests/                 # Automated unit tests
├── requirements.txt
├── run.bat                # Windows launcher
└── .gitignore
```

## Requirements

- Python 3.10 or newer (the development environment used Python 3.12).
- A working microphone for live transcription.
- Windows, macOS, or Linux. Tkinter and PortAudio may require OS-specific setup.
- Internet access for the first download of Faster-Whisper model weights. After the weights are downloaded, inference runs locally.

## Installation and running

### Windows

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Alternatively, after installing the dependencies, double-click `run.bat`.

### Linux

Install the system packages required by Tkinter and PortAudio (for example, `python3-tk` and `libportaudio2`), create a virtual environment, install `requirements.txt`, and run:

```bash
python app.py
```

## Using the application

1. Start the app.
2. Select a Whisper model and transcription language.
3. Select the microphone input device.
4. Press **Start** and speak naturally. Partial text should appear while speech is ongoing.
5. Press **Stop** to finalise the session and display the transcript and speaking statistics.
6. Session files are saved locally in `sessions/`. This folder is ignored by Git because session transcripts and related logs may contain personal information.

## ASR evaluation

The evaluation script compares a reference transcript with model output and records WER, CER, latency, RTF, and alignment-based error examples.

Example commands (place the corresponding WAV recordings in `data/` first):

```bash
python evaluate.py --audio data/baseline_01.wav --ref data/baseline_01.txt --condition baseline --model tiny --repetition-penalty 1.0 --no-repeat-ngram 0 --variant final
python evaluate.py --audio data/baseline_01.wav --ref data/baseline_01.txt --condition baseline --model base --repetition-penalty 1.0 --no-repeat-ngram 0 --variant final
```

### Included experiment results

The selected baseline results contain three recordings evaluated with both Whisper Tiny and Whisper Base:

| Model | Average WER | Average CER | Average partial latency | Average RTF |
|---|---:|---:|---:|---:|
| Whisper Tiny | 34.60% | 11.73% | 0.948 s | 0.883 |
| Whisper Base | 20.54% | 6.75% | 1.831 s | 1.005 |

On these baseline samples, Whisper Base produced lower average WER/CER, while Whisper Tiny had lower measured partial latency. These results describe the tested recordings and setup; they are not a guarantee of performance for every speaker or device.

These figures come from the `final` run of 17 December 2026 (`results/final_results.csv`). An earlier run of 16 December (`split_rp1.0`) gave the same WER/CER but lower latency (Tiny 0.827 s, RTF 0.808; Base 1.646 s, RTF 0.990), so timing varies between runs on the same recordings.

### Earlier experiments

`results/history/` keeps the earlier outputs, and `results/history/results.csv` lists every recorded run, including the final ones.

- Whisper Tiny on `baseline_02`: WER 48.2% in the first run, 38.9% in the `split_rp1.0` run.
- Filler-preservation prompt (`prompt`, Whisper Base, `baseline_01` and `baseline_03`): average WER 23.7%, compared with 19.7% in the `final` run on the same two recordings.

The selected background-noise experiment contains two separately recorded noise-condition samples:

| Model | Average WER |
|---|---:|
| Whisper Tiny | 40.32% |
| Whisper Base | 19.73% |

**Noise experiment limitation:** the noise-condition recordings were separate recordings made using the same scripts as the baseline samples. They were not produced by adding controlled noise to the exact same clean recordings. Therefore, the WER differences cannot be attributed solely to background noise as a controlled causal effect.

### Metric definitions

- **WER (Word Error Rate):** word-level transcription error rate against a manually prepared reference transcript.
- **CER (Character Error Rate):** character-level transcription error rate.
- **Partial latency:** delay associated with partial transcription updates, as measured by the application/evaluation pipeline.
- **RTF (Real-Time Factor):** inference time divided by the corresponding audio duration. A value below 1 means inference took less time than the audio duration for that measurement.

Measured model/application latency does not necessarily include every microphone-driver delay or the full user-perceived delay.

## Automated tests

Run the test suite from the project directory:

```bash
python -m unittest discover -s tests -v
```

The latest reviewed project build passed **49/49 automated unit tests**. These tests exercise core logic with test doubles/mocked components. Passing unit tests does not replace testing with a real microphone, on the target operating system, or with real target users.

## Known limitations

- Faster-Whisper/Whisper is not a native streaming ASR model. Partial text is produced by repeatedly processing the current speech segment, so partial output may change as more audio arrives.
- Recognition accuracy can vary with speaker, pronunciation, accent, speaking speed, microphone, and background noise.
- Whisper may omit fillers such as “eee” and “emm”; filler counts are based on recognised transcript text and are estimates, not guaranteed counts of every spoken filler.
- Words such as “jadi”, “kayak”, “nah”, and “terus” can be ordinary discourse words as well as fillers. Their classification is heuristic and context-dependent.
- Speaking-speed thresholds are configurable heuristics, not universal presentation standards. WPM is estimated from recognised words and can be affected by transcription omissions.
- The experimental filler-preservation prompt is disabled by default because prior tests on the available samples showed worse WER.
- Formal user testing with at least five target users and final report completion remain to be done.

## Privacy and repository hygiene

Do not commit private session transcripts, personal recordings, microphone logs, or other sensitive data. The `sessions/` folder and local WAV recordings are ignored by Git by default. Review every file before making the repository public.

This repository package intentionally excludes the local `.venv`, Python cache files, and private session logs. Install dependencies from `requirements.txt` instead of uploading a virtual environment.

## AI use

AI tools were used during parts of brainstorming, implementation, debugging, testing, and documentation. The AI Usage Log and AI Usage Declaration belong in the Technical Report. The student remains responsible for reviewing the code, verifying results, and understanding the implementation.

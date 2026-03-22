# Clinical Pathway Time Detective

Extract patient hospital trajectories from HIS (Hospital Information System), construct actual process maps, compare with standard clinical pathways, and use LLM to generate narrative reports explaining "why deviations occurred" — helping the quality control department understand the causes of pathway variations.

## Features

- **Trajectory Extraction**: Read patient hospital trajectory data from HIS-exported CSV/Excel files
- **Process Discovery**: Use PM4Py to discover actual process maps from trajectory data
- **Compliance Checking**: Compare actual pathways with standard clinical pathways, identifying three types of deviations (sequence deviation, missing steps, extra steps)
- **LLM Narrative Generation**: Feed deviation nodes to LLM to generate natural language deviation reason reports
- **Visual Report**: Generate HTML reports with charts, including process diagrams, deviation statistics, and LLM narratives
- **Statistical Analysis**: Aggregate deviation statistics by department, diagnosis, time period, etc.
- **Anomaly Detection**: Use statistical methods to detect anomalous trajectories

## Tech Stack

- Python (PM4Py + LLM SDK + Visualization)
- PM4Py: Process Mining
- Pandas: Data Processing
- Matplotlib/Graphviz: Visualization
- Jinja2: Template Engine
- Anthropic/OpenAI: LLM Narrative Generation
- Click: Command-Line Interface

## Installation

```bash
# Clone the project
git clone <repository-url>
cd clinical-pathway-time-detective

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Configure API Key
cp .env.example .env
# Edit .env and fill in your API Key
```

## Usage

### Demo Mode

```bash
python -m src.cli demo
```

### Analyze Trajectories

```bash
python -m src.cli analyze \
  --trajectory data/sample_trajectories.csv \
  --pathway data/standard_pathways/acute_appendicitis.json \
  --output output/
```

### Generate Report

```bash
python -m src.cli report \
  --trajectory data/sample_trajectories.csv \
  --pathway data/standard_pathways/acute_appendicitis.json \
  --format html
```

### CLI Help

```bash
python -m src.cli --help
```

## Project Structure

```
clinical-pathway-time-detective/
├── README.md
├── .gitignore
├── requirements.txt
├── .env.example
├── buymeacoffee.png
├── data/
│   ├── sample_trajectories.csv
│   └── standard_pathways/
│       ├── acute_appendicitis.json
│       ├── cholecystectomy.json
│       └── cap.json
└── src/
    ├── __init__.py
    ├── models.py
    ├── loaders.py
    ├── process_mining.py
    ├── conformance.py
    ├── narrator.py
    ├── reporter.py
    ├── visualizer.py
    ├── analytics.py
    ├── anomaly.py
    ├── config.py
    ├── cli.py
    └── templates/
```

## Sample Data

The project includes standard clinical pathways for 3 common conditions:

- Acute Appendicitis
- Cholecystectomy
- Community-Acquired Pneumonia (CAP)

Sample trajectory data contains 30 simulated patient trajectories with various deviation scenarios.

## Output Report

HTML report includes:

- Process diagram (Graphviz SVG format)
- Deviation statistics charts (bar charts, pie charts)
- LLM-generated deviation narratives
- Filterable by department, diagnosis, and date
- Responsive design, viewable on mobile

## Example Output Screenshots

After running `python -m src.cli demo`, HTML report preview:

![HTML Report Screenshot](docs/report_screenshot.png)

**The report contains the following core modules:**

- **Top Navigation**: Filter data by department, diagnosis, and date range
- **Process Diagram Panel**: Graphviz SVG visualization with legend on the left
- **Compliance Score**: Donut chart showing overall compliance rate
- **Deviation Statistics**: Bar chart showing proportion of each deviation type
- **LLM Narrative Section**: Natural language explanation of deviation reasons
- **Patient Detail Table**: Expandable to view deviation details for each trajectory

## License

MIT License

# Stage 02 – Tools Setup and Environment Check

## Overview

Stage 02 prepares and verifies the development environment before starting the news data preprocessing stage.

This stage checks that the required Python libraries are installed, confirms connectivity to the PostgreSQL database used by the project, verifies the availability of the raw articles table, checks available disk space, and prepares the output directories for subsequent stages.

The purpose is to ensure that all project notebooks use the same database and that the environment is ready for processing the collected news articles.

## Objectives

- Verify the Python environment and required dependencies.
- Check PostgreSQL database connectivity.
- Confirm that the project is connected to the correct database.
- Inspect available database tables and their approximate sizes.
- Count the raw articles stored in the database.
- Check available disk space before preprocessing.
- Create the required output directories for upcoming stages.

## Tools and Technologies

| Tool | Purpose |
|---|---|
| Python 3 | Main programming language |
| PostgreSQL | Stores raw and processed news articles |
| psycopg2 | Connects Python notebooks to PostgreSQL |
| pandas | Displays database information and package status |
| NumPy | Numerical operations |
| Matplotlib | Data visualization support |
| VS Code | Development environment |
| Jupyter Notebook | Interactive execution and documentation |

### Optional Libraries

The following libraries are intended for later stages and are checked as optional dependencies:

- scikit-learn – feature engineering and machine learning support.
- NLTK – natural language processing utilities.
- Seaborn – additional visualization capabilities.

## Database Configuration

The notebook uses a PostgreSQL connection string (DSN) to connect to the project's database.

Connection settings are loaded in the following priority:

1. `DB_DSN` environment variable.
2. `dsn.txt` in the current directory.
3. `scraping/dsn.txt`.
4. `../scraping/dsn.txt`.

Example connection string:

```text
postgresql://postgres:PASSWORD@localhost:5432/news
```

The notebook identifies the connection source and checks whether the environment variable and local configuration files contain different connection strings.

**Security:** The database password should not be committed to version control. Keep `dsn.txt` private and add it to `.gitignore`.

## Implementation Workflow

### 1. Python and Library Verification

Checks the Python version and operating system, then verifies the installation status and versions of required and optional Python packages.

Missing required packages are reported with installation instructions.

### 2. PostgreSQL Database Connection

Establishes a connection using the configured DSN.

The notebook retrieves:

- Current database name.
- Database user.
- PostgreSQL server port.
- PostgreSQL version.
- Database size.

### 3. Database Table Inspection

Inspects tables and views in the current database schema.

The expected raw input table is:

`articles`

The notebook also checks for tables expected in subsequent stages:

- `articles_preprocessed`
- `article_decisions`
- Related validation views.

An exact count of records in the raw `articles` table is retrieved.

### 4. Disk Space Verification

Checks the PostgreSQL raw table size and available disk space in the current working directory.

A minimum of approximately 1.3 times the raw table size is used as the readiness threshold for the next preprocessing stage.

This is a preliminary storage check, not a guarantee of sufficient space for every processing operation.

### 5. Project Directory Preparation

Creates the following directories under `outputs/` if they do not already exist:

```text
outputs/
├── 03_preprocessing/
├── 04_validation/
├── 05_eda_labeling/
└── 06_feature_engineering/
```

### 6. Project Workflow Reference

The notebook documents the overall project sequence:

| Stage | Component | Main responsibility |
|---|---|---|
| 01 | News Scraping | Collect news articles and store raw records in PostgreSQL. |
| 02 | Tools Setup | Verify the environment, database, and storage readiness. |
| 03 | Preprocessing | Clean article text, URLs, dates, and related fields. |
| 04 | Validation | Assess data quality, duplicates, and validation issues. |
| 05 | EDA and Labelling | Explore the dataset and prepare labelled data. |
| 06 | Feature Engineering | Prepare features for machine learning. |

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

For VS Code, ensure that the Jupyter extension is installed and that the notebook is using the correct Python environment.

## Configuration

Set the PostgreSQL connection string using either an environment variable or a private `dsn.txt` file.

Windows PowerShell example:

```powershell
$env:DB_DSN="postgresql://postgres:PASSWORD@localhost:5432/news"
```

Alternatively, create a `dsn.txt` file containing the connection string on a single line.

## Running the Notebook

Open the notebook:

```text
02_tools_setup.ipynb
```

Run all cells sequentially.

Review the outputs to confirm:

- Required Python packages are available.
- PostgreSQL connection succeeds.
- The expected raw articles table exists.
- The raw article count can be retrieved.
- Available disk space meets the preliminary requirement.
- Output directories have been created.

## Expected Outcome

After successful execution, the development environment and database are verified, and the required project directories are prepared.

The notebook does not scrape, clean, modify, label, or train on news articles. Those operations belong to later project stages.

## Next Stage

**Stage 03 – News Data Preprocessing**

The next stage uses the raw articles stored in PostgreSQL to perform data cleaning and prepare the preprocessed article records for subsequent validation and analysis.

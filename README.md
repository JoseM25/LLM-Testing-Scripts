# LLM-Testing-Scripts
Testing Scripts made for the research titled: English or Spanish prompts: Effect of language prompt on LLM code generation quality

## Usage:

1. (Recommended) Set up a Virtual Environment:

   * **Install `virtualenv`**:
   
   If not done already, install `virtualenv` using pip:

   ```bash
   pip install virtualenv
   ```

   * **Create a Virtual Environment**

   From the project's root directory, open the terminal and create a virtual environment:

   ```bash
   virtualenv llm_scripts_venv
   # or 
   python3 -m venv llm_scripts_venv
   ```

   * **Activate the Virtual Environment**:

      * **Command Prompt (cmd)**:

        ```bash
        llm_scripts_venv\Scripts\activate.bat 
        ```

      * **PowerShell**:

        ```powershell
        llm_scripts_venv\Scripts\activate.ps1
        ```

      * **Unix-like terminals**:

        ```bash
        source llm_scripts_venv/Scripts/activate
        ```

   **Note:** To deactivate the virtual environment when you're done, simply type `deactivate` in your terminal.


   If the virtual enviroment is active the dependencies will be install there and not in your root python enviroment.

2. Install dependencies:

   To install the required project dependencies from requirements.txt:

   ```bash
   pip install -r requirements.txt
   ```

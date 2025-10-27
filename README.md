# LLM-Testing-Scripts
Testing Scripts made for the research titled: English or Spanish prompts: Effect of language prompt on LLM code generation quality

## Results
All of the research project's results are written on the results/ subfolder.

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

3. Compile and run the language setup script:

   The `mxeval/language_setup/ubuntu.sh` script prepares language-specific tooling needed for later steps.

   * **Make the script executable** (skip if already executable):

     ```bash
     chmod +x mxeval/language_setup/ubuntu.sh
     ```

   * **Run the script** from the project root:

     ```bash
     ./mxeval/language_setup/ubuntu.sh
     ```

   The script compiles the necessary components and installs supporting assets required for the evaluation pipeline.

4. Execute the helper scripts individually:

   Each module in the `Scripts/` directory performs a different part of the evaluation workflow. Open the desired script and adjust the configuration variables defined near the top of the file to tailor the run (changing model names or dataset paths).

   * **Run a script** (replace `model_script_async.py` with the specific file you need):

     ```bash
     python Scripts/script_name.py
     ```

   Re-run this step for each script you wish to execute so their outputs stay aligned with your customized parameters.

5. Run the Pass@K evaluation:

   The `eval_passatk.py` script uses previous results and computes the Pass@K metrics. Before running it, review the configuration block at the top of the file and adjust any variables (input directories, `k` values) to match how the model scripts were ran.

   ```bash
   python Scripts/eval_passatk.py
   ```

   The script writes its summary to the console and any configured output locations, completing the evaluation process.

**Special Notes:** Make sure all dependencies were properly installed. Mxeval tool has some limitations, as the need to use phased or outdated packages that might not be available on modern distros. A container with Ubuntu 22.04 was used for current results.
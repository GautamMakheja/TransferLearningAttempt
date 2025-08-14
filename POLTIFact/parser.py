import pandas as pd
import json

def filter_and_export_data(input_json_path, output_csv_path):
    """
    Parses a JSON file, filters the data based on specific criteria,
    and exports the results to a CSV file.
    
    Args:
        input_json_path (str): The path to the input JSON file.
        output_csv_path (str): The path to the output CSV file.
    """
    
    filtered_data = []
    
    # The JSON data is in a line-delimited format, so we read it line by line
    with open(input_json_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                statement = item.get('statement', '')
                verdict = item.get('verdict', '')
                
                # Condition 1: Filter for only 'true' and 'false' verdicts
                # We also normalize the verdict to lowercase for a consistent check
                if verdict.lower() in ['true', 'false']:
                    
                    # Condition 2: Filter for statements with less than 500 characters
                    if len(statement) < 500:
                        
                        # Add the statement and verdict to our list
                        filtered_data.append({
                            'statement': statement,
                            'verdict': verdict.lower()  # Standardize to lowercase
                        })

            except json.JSONDecodeError as e:
                print(f"Error decoding JSON on line: {line.strip()}. Error: {e}")
                continue
    
    # Create a new DataFrame from the filtered data
    df_filtered = pd.DataFrame(filtered_data)
    
    # Export the DataFrame to a CSV file
    df_filtered.to_csv(output_csv_path, index=False)
    
    print(f"Successfully filtered {len(df_filtered)} rows.")
    print(f"Data saved to {output_csv_path}")

# Define the file paths
input_file = "politifact_factcheck_data.json"
output_file = "limiteddataset.csv"

# Run the function
filter_and_export_data(input_file, output_file)


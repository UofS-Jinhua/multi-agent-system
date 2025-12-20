import mysql.connector
import os
import sys
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def create_database():
    # Get credentials from environment variables or use defaults
    host = os.environ.get("MYSQL_HOST", "localhost")
    port = int(os.environ.get("MYSQL_PORT", 3306))
    user = os.environ.get("MYSQL_USER", "root")
    password = os.environ.get("MYSQL_PASSWORD", "")
    database = os.environ.get("MYSQL_DB", "multi_agent_db")

    print(f"Connecting to MySQL at {host}:{port} as {user}...")

    try:
        # Connect to MySQL Server (no database selected yet)
        conn = mysql.connector.connect(
            host=host,
            port=port,
            user=user,
            password=password
        )
        cursor = conn.cursor()

        # Create database
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {database}")
        print(f"Database '{database}' created or already exists.")

        # Select the database
        cursor.execute(f"USE {database}")

        # Create table
        create_table_query = """
        CREATE TABLE IF NOT EXISTS qa_pairs (
            id INT AUTO_INCREMENT PRIMARY KEY,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            source VARCHAR(255) NOT NULL,
            timestamp DOUBLE
        )
        """
        cursor.execute(create_table_query)
        print("Table 'qa_pairs' created or already exists.")

        conn.commit()
        cursor.close()
        conn.close()
        print("Setup completed successfully.")

    except mysql.connector.Error as err:
        print(f"Error: {err}")
        print("Please ensure your MySQL server is running and credentials are correct.")
        print("You can set MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DB environment variables.")
        sys.exit(1)

if __name__ == "__main__":
    create_database()

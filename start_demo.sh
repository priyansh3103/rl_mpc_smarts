#!/bin/bash

# Start Envision server in the background
echo "Starting Envision server..."
cd /home/ams-lab/Desktop/Priyansh_smarts/smarts_repo
source ../smarts_env/bin/activate
python -m envision.server &
ENVISION_PID=$!

# Wait a moment for server to start
sleep 3

# Run the simulation
echo "Starting SMARTS simulation..."
cd /home/ams-lab/Desktop/Priyansh_smarts
python run_smarts.py

# Clean up Envision server when simulation is done
echo "Simulation finished. Stopping Envision server..."
kill $ENVISION_PID

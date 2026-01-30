#!/bin/bash
# Run Math and Physics Model Evaluations in Parallel

echo "Starting Math and Physics Model Evaluations..."
echo "=============================================="
echo ""
echo "Make sure the models are running:"
echo "  - Math model on port 8000"
echo "  - Physics model on port 8001"
echo ""
echo "Press Ctrl+C to stop"
echo ""

cd "$(dirname "$0")"

# Run both evaluations in parallel
python test_math_model.py &
MATH_PID=$!

python test_physics_model.py &
PHYSICS_PID=$!

# Wait for both to complete
wait $MATH_PID
MATH_EXIT=$?

wait $PHYSICS_PID
PHYSICS_EXIT=$?

echo ""
echo "=============================================="
echo "Evaluation Complete"
echo "=============================================="
echo "Math model exit code: $MATH_EXIT"
echo "Physics model exit code: $PHYSICS_EXIT"
echo ""
echo "Results:"
echo "  - math_model_results.json"
echo "  - physics_model_results.json"

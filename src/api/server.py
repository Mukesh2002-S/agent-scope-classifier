import asyncio
import logging
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from src.classifier.engine import ScopeClassificationEngine
from src.classifier.models import ClassificationRequest, ClassificationResponse

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Scope Classification Service",
    description="Real-time scope classifier for AI agents",
    version="0.1.0"
)

# Initialize classifier engine
classifier_engine = ScopeClassificationEngine()


@app.on_event("startup")
async def startup():
    logger.info("Scope Classifier service starting...")


@app.get("/health")
async def health():
    return {"status": "OK"}


@app.post("/classify", response_model=ClassificationResponse)
async def classify(request: ClassificationRequest) -> ClassificationResponse:
    """
    Classify an agent action against its declared scope.

    Returns:
    - IN_SCOPE: Action is within declared scope
    - OUT_OF_SCOPE: Action violates scope (alert immediately)
    - NEEDS_REVIEW: Borderline case, human review recommended
    """

    try:
        logger.info(f"Classifying action for agent {request.action.agent_id}")
        result = await classifier_engine.classify(request)
        logger.info(f"Classification result: {result.scope_check.value} (confidence: {result.confidence:.2f})")
        return result

    except Exception as e:
        logger.error(f"Classification failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-classify")
async def batch_classify(requests: List[ClassificationRequest]):
    """
    Classify multiple actions at once.
    """

    results = []
    for request in requests:
        try:
            result = await classifier_engine.classify(request)
            results.append(result)
        except Exception as e:
            logger.error(f"Batch classification error: {str(e)}")
            results.append({"error": str(e)})

    return {"results": results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
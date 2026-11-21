"""The review API: the blinded queue, photos and the owner's decisions.

Every route needs a session. What is sent, and what is deliberately not:

* sent: item numbers, item kind (identity / pair), photo roles
  (registration / punch), photo URLs by *position*, the allowed verdicts, the
  latest decision;
* **never sent**: why an item is in the queue, which photos the audit doubted,
  whether an item is a control, any part of a pid, employee ids, image ids,
  file paths. No per-person code either: a stable one would let a reviewer see
  that one person appears in several items, which hints at why they were queued.

Photos are the 112x112 aligned crops from phase 3, served as PNG bytes with
``no-store``; they are addressed by (item, position), so no image id or path
appears in a URL, the browser history or a log.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from bharatface.noise import review
from bharatface.privacy import access_log
from bharatface.vision import alignment

from ...schemas import (
    DecisionRequest,
    ReviewDecision,
    ReviewItem,
    ReviewPhoto,
    ReviewQueue,
    ReviewQueueEntry,
    ReviewSide,
)
from ...security import require_csrf_header, require_session

router = APIRouter(
    prefix="/api/v1/review", tags=["review"], dependencies=[Depends(require_session)]
)

QUESTIONS = {
    "identity": "Are all these photos the same person as the registration photo (first)? "
    "Mark any photo that shows someone else.",
    "pair": "Are Person A and Person B the same person?",
}


def _queue(request: Request) -> review.Queue:
    try:
        return review.Queue(request.app.state.private_root)
    except review.ReviewError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no review queue yet") from None


def _decision(entry: dict | None) -> ReviewDecision | None:
    if entry is None:
        return None
    return ReviewDecision(verdict=entry["verdict"], marked=entry["marked"])


@router.get("/queue", response_model=ReviewQueue)
def queue(request: Request) -> ReviewQueue:
    q = _queue(request)
    decided = review.latest(request.app.state.private_root)
    entries = [
        ReviewQueueEntry(
            item=number,
            kind=item["kind"],
            photos=len(q.photos.get(number, [])),
            decided=number in decided,
        )
        for number, item in sorted(q.items.items())
    ]
    return ReviewQueue(items=len(entries), decided=sum(e.decided for e in entries), entries=entries)


@router.get("/items/{number}", response_model=ReviewItem)
def item(number: int, request: Request) -> ReviewItem:
    q = _queue(request)
    try:
        meta = q.item(number)
    except review.ReviewError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no such item") from None
    photos = q.photos.get(number, [])
    sides = []
    for side in ("a", "b"):
        rows = [(k, p) for k, p in enumerate(photos) if p["side"] == side]
        if not rows:
            continue
        label = "Person A" if side == "a" else "Person B"
        sides.append(
            ReviewSide(
                label=label if meta["kind"] == "pair" else "Person",
                photos=[
                    ReviewPhoto(
                        index=k, role=p["role"], url=f"/api/v1/review/items/{number}/photos/{k}"
                    )
                    for k, p in rows
                ],
            )
        )
    return ReviewItem(
        item=number,
        items=len(q),
        kind=meta["kind"],
        question=QUESTIONS[meta["kind"]],
        verdicts=list(review.VERDICTS[meta["kind"]]),
        sides=sides,
        decision=_decision(review.latest(request.app.state.private_root).get(number)),
    )


@router.get("/items/{number}/photos/{index}", response_class=Response)
def photo(number: int, index: int, request: Request) -> Response:
    q = _queue(request)
    try:
        p = q.photo(number, index)
    except review.ReviewError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no such photo") from None
    path = alignment.crop_path(request.app.state.private_root, p["pid"], p["image_id"], "scrfd")
    try:
        data = path.read_bytes()
    except OSError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="photo unavailable") from None
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="photo unavailable")
    return Response(content=data, media_type="image/png")


@router.post(
    "/items/{number}/decision",
    response_model=ReviewDecision,
    dependencies=[Depends(require_csrf_header)],
)
def decide(number: int, body: DecisionRequest, request: Request) -> ReviewDecision:
    root = request.app.state.private_root
    q = _queue(request)
    try:
        entry = review.record(root, q, number, body.verdict, body.marked)
    except review.ReviewError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from None
    access_log.record(
        root, "review-decision", details={"verdict": body.verdict, "marked": len(entry["marked"])}
    )
    return _decision(entry)

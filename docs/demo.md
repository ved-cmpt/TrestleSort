# A 60-second walkthrough

1. Open the app and select **Try a work order**.
2. Pick the return fan example and select **Suggest trade**. The track diagram shows the suggested trade, the four others and their scores. The trade and the issue are right. The review order says Routine although a line is waiting, which is why every suggestion needs a check.
3. Pick the unclear example. The order leaves the main line, and the reason is written under the diagram. A person decides.
4. Type something the model has never seen, such as `Zorbit quantiser flummoxed again`. TrestleSort says the wording is new and asks for a review.
5. Open **Review queue**, choose an order and pick your own labels. The suggested trade and issue stay hidden until you ask, so they can't sway you. The list does show the suggested review order.
6. Select **Export** to download your reviews. They live in your session only. A second visitor never sees them.
7. Open **Models** to see how each model did across the development folds, and which trades get mixed up on held-out orders.

**Guided demo** in the sidebar takes the same route one step at a time.

## A question worth asking

**How do you know the test score isn't inflated by similar wording on both sides?**

Every scenario has several wordings, and all of them stay on one side of the split. The check in `scripts/verify_release.py` looks for shared scenarios, record IDs and repeated text across the split and across the development folds. It was written without reading the training code, and it recalculates the scores from the saved predictions.

What this does not prove: all scenarios come from one library with one writing style, so real requests would be harder.

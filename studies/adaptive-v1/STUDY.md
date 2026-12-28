# Adaptive paired-view study

Can v3 use unlabeled evidence to choose a representation that improves joint digit clustering? The benchmark belongs to the same [paired-measurement study](../../README.md). The factory revision is [recorded here](registration.json). All five interventions use a fresh decision history. A previous trial with a different planner was interrupted before grading. Its decisions and measurements are excluded from the new history.

The [protocol](protocol.json) fixes the design catalog and selection rule. The [controller](controller.py) passes the complete validation history to the factory planner. The [worker](worker.py) runs each configuration on Locust. Round zero measures the baseline. Rounds one through five each allow one new design. The planner has no label feedback or web access. The controller selects the highest eligible score, retaining the incumbent on ties.

Development uses the original 54,000 training and 6,000 validation pairs. Final grading compares the locked selection and the original representation on ten matched restarts with fresh noise on previously evaluated images. This is a development replay. The primary endpoint is the difference in mean joint clustering accuracy across both conditions.

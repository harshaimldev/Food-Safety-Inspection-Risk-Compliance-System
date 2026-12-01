# Compliance workflow update

## Added
- Third role: restaurant, with a dedicated corrective-action portal.
- Violation-wise reports linked to source inspection and establishment.
- Restaurant submissions with corrective-action text and optional image/PDF evidence.
- Inspector-only verification decisions: verified resolved, rejected, or re-inspection required.
- Verification audit records with reviewer, decision, notes, and timestamp.
- Manager compliance overview and manager-created restaurant accounts mapped to establishments.
- Compliance overlay on establishment risk detail and additional rule-based Data Assistant queries.
- `upgrade_db.py` for in-place migration of an existing database.

## Important model limitation
The existing Model A and Model B artifacts were not retrained with compliance fields. The interface displays compliance case counts as a separate operational overlay; it does not change the model probability. The sample CSV has no verified corrective-action history, so claiming that the ML model learned compliance behaviour would be incorrect.

## Sample-data handling
Rows loaded by the initial sample-data setup are labelled `historical_review` so they are not presented as current unresolved complaints. New inspection CSV uploads create `open` compliance cases. The demo restaurant login is linked to the first establishment in the bundled sample data that has at least one violation.

## Validation performed in the build environment
- Python syntax compilation: passed.
- Inline JavaScript syntax check with Node: passed.
- SQLite schema, role migration simulation, foreign-key check, sample-data ingestion, case seeding, and repeat-ingestion preservation checks: passed.
- Full Flask acceptance suite could not be executed in the build environment because Flask/Werkzeug are not installed there. Run `python tests/test_acceptance.py` after installing `requirements.txt` on the target machine.

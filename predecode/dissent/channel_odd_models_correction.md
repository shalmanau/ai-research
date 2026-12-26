# Reusing integer identifiers

The initial invocation of channel_odd_models.py stopped before scoring any plane. The original MiniLM packet stored string IDs such as "2432", while the saved split from channel_models.py used int64 IDs. As in that original loader, this patch casts the string values to int64 before looking up fixed cohorts. The checks for exact source order, disjoint IDs and counts are unchanged. The original code and checksum are in archive/channel_odd_models_before_id_cast.py and archive/channel_odd_models_before_id_cast.sha256.

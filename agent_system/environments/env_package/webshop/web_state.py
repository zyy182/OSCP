"""Truth-only WebShop shopping-configuration projection, never an inventory.

No goal, reward, catalogue, search query or session-history fields are consulted.
Unknown/inconsistent state returns None; a known empty configuration is a valid
empty fact set. The caller must bind task_id to an explicit successful goal reset.
"""
from copy import deepcopy
from urllib.parse import unquote, urlsplit


def capture_webshop_state(session, current_url, *, session_id, base_url,
                          task_id, episode_id=None, native_done=None):
    """Return a detached OSCP envelope or None, without changing simulator state.

    native_done is the CURRENT step return value, never session['done']. A /done/
    route proves commitment even on a subsequent ineffective action. Conversely
    a fresh terminal return without that native route is inconsistent/unknown.
    """
    if (not isinstance(session, dict) or not isinstance(task_id, str)
            or not task_id.isascii() or not task_id.isdigit()
            or not isinstance(session_id, str) or not session_id
            or not isinstance(current_url, str) or not isinstance(base_url, str)
            or (native_done is not None and type(native_done) is not bool)
            or (episode_id is not None and not isinstance(episode_id, str))):
        return None
    try:
        url, base = urlsplit(current_url), urlsplit(base_url)
    except ValueError:
        return None
    if (url.scheme, url.netloc) != (base.scheme, base.netloc):
        return None
    # SimBrowser uses native unescaped paths; only the route/session/ASIN prefix
    # matters. Never use get_page_name's substring search (queries can say done).
    parts = url.path.strip('/').split('/')
    if len(parts) == 1 and unquote(parts[0]) == session_id:
        route = 'index'
    elif (len(parts) >= 2 and parts[0] in
          ('search_results', 'item_page', 'item_sub_page', 'done')
          and unquote(parts[1]) == session_id):
        route = parts[0]
    else:
        return None
    if 'asin' not in session or 'options' not in session:
        return None
    asin, options = session['asin'], session['options']
    if not isinstance(options, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in options.items()):
        return None
    purchased = route == 'done'
    if native_done is True and not purchased:
        return None
    if route in ('index', 'search_results'):
        if asin is not None or options:
            return None
        facts = []
    else:
        if (not isinstance(asin, str) or not asin or len(parts) < 3
                or unquote(parts[2]) != asin):
            return None
        facts = [('active_product', asin)]
        facts.extend(('selected_option', asin, k, v) for k, v in options.items())
        if purchased:
            facts.append(('purchased', asin))
            facts.extend(('purchased_option', asin, k, v) for k, v in options.items())
    envelope = {'schema': 'oscp-state-v1', 'env': 'webshop', 'task_id': task_id,
                'projection': 'shopping_configuration_v1', 'provenance': 'webshop.session.v1',
                'facts': [list(f) for f in sorted(set(facts))], 'valid': True}
    if episode_id is not None:
        envelope['episode_id'] = episode_id
    return deepcopy(envelope)

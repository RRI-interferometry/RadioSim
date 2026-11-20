"""Raw VizieR VOTable answers that astroquery parses into an empty TableList.

Captured from the CfA mirror ``vizier.cfa.harvard.edu`` (VizieR 7.6.1) on
2026-11-20 with ``Vizier.query_region_async`` for a 10 arcsec cone around the
VLASS component at RA 149.59541608, Dec +2.79189361 deg (Ftot 15.392 mJy,
``DupFlag = 0``, ``QualFlag = 1``, ``MainSample = 0``). Both are HTTP 200.

``EMPTY_SELECTION_VOTABLE`` answers ``J/ApJS/255/30`` with the default VLASS
constraints (``Ftot >= 2.5``, ``DupFlag = 0,1``, ``MainSample = 1``): the
component exists but fails the selection, so the server sends no ``TABLE``
and no ``Error`` INFO. ``CATALOG_NOT_FOUND_VOTABLE`` answers a catalogue id
that does not exist (``J/ApJS/255/999``): also no ``TABLE``, but ``INFO``
elements named ``Error``. The bytes are the server's, unchanged.
"""

EMPTY_SELECTION_STATUS = 200
EMPTY_SELECTION_VOTABLE = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
    b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
    b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
    b" <DESCRIPTION>\n"
    b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
    b"    Date: 2026-11-20T06:07:22 [V7.6.1]\n"
    b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
    b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
    b" </DESCRIPTION>\n"
    b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
    b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
    b'<INFO name="request_date" value="2026-11-20T06:07:22">  Query execution date</INFO>\n'
    b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=J/ApJS/255/30&amp;-out.max=unlimited&amp;-out=RAJ2000,DEJ2000,Ftot,DCMaj,DCMin,DCPA,DupFlag,MainSample&amp;Ftot=&amp;gt;=2.5&amp;DupFlag==0,1&amp;MainSample==1&amp;-c=149.59542227+2.79188863&amp;-c.rs=10.0&amp;">  Full request URL (POST)</INFO>\n'
    b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
    b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
    b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"\n"
    b"<INFO name=\"Warning\" value=\"Column 'RAJ2000' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DEJ2000' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'Ftot' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCMaj' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCMin' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCPA' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DupFlag' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'MainSample' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b'<INFO name="Warning" value="Bad col/cst &quot;Ftot=&gt;=2.5&quot;, table: J/ApJS/255/30/subtile"/>\n'
    b'<INFO name="Warning" value="Bad col/cst &quot;DupFlag==0,1&quot;, table: J/ApJS/255/30/subtile"/>\n'
    b'<INFO name="Warning" value="Bad col/cst &quot;MainSample==1&quot;, table: J/ApJS/255/30/subtile"/>\n'
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"</VOTABLE>\n"
)

CATALOG_NOT_FOUND_STATUS = 200
CATALOG_NOT_FOUND_VOTABLE = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
    b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
    b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
    b" <DESCRIPTION>\n"
    b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
    b"    Date: 2026-11-20T06:07:22 [V7.6.1]\n"
    b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
    b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
    b" </DESCRIPTION>\n"
    b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
    b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
    b'<INFO name="request_date" value="2026-11-20T06:07:22">  Query execution date</INFO>\n'
    b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=J/ApJS/255/999&amp;-out.max=unlimited&amp;-out=RAJ2000,DEJ2000,Ftot,DCMaj,DCMin,DCPA,DupFlag,MainSample&amp;Ftot=&amp;gt;=2.5&amp;-c=149.59542227+2.79188863&amp;-c.rs=10.0&amp;">  Full request URL (POST)</INFO>\n'
    b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
    b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
    b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
    b'<INFO ID="Error" name="Error" value="Table or Catalog not found: J/ApJS/255/999"/>\n'
    b"\n"
    b'<INFO name="Warning" value="can\'t find table or catalogue: J/ApJS/255/999"/>\n'
    b'<INFO name="Error" value=" "/>\n'
    b'<INFO name="Error" value=" --POSTGRES MSG db=0"/>\n'
    b'<INFO name="Error" value=" Report from: stdb_pg,     Status: STDB_ERR "/>\n'
    b'<INFO name="Error" value="ERROR:  syntax error at or near &quot;COMMIT&quot; LINE 1: ...FROM METAcat WHERE name=\'#**"/>\n'
    b'<INFO name="Error" value="error (J/ApJS/255/999)\' COMMIT                                                "/>\n'
    b'<INFO name="Error" value="                  ^ "/>\n'
    b'<INFO name="Error" value="ERROR:  syntax error at or near &quot;COMMIT&quot; LINE 1: ...FROM METAcat WHERE name=\'#**"/>\n'
    b'<INFO name="Error" value="error (J/ApJS/255/999)\' COMMIT                                                "/>\n'
    b'<INFO name="Error" value="                  ^ "/>\n'
    b'<INFO name="QUERY_STATUS" value="ERROR">\n'
    b"\n"
    b" --POSTGRES MSG db=0\n"
    b" Report from: stdb_pg,     Status: STDB_ERR\n"
    b'ERROR:  syntax error at or near "COMMIT" LINE 1: ...FROM METAcat WHERE name=\'#**\n'
    b"error (J/ApJS/255/999)' COMMIT\n"
    b"                  ^\n"
    b'ERROR:  syntax error at or near "COMMIT" LINE 1: ...FROM METAcat WHERE name=\'#**\n'
    b"error (J/ApJS/255/999)' COMMIT\n"
    b"                  ^\n"
    b"</INFO>\n"
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"</VOTABLE>\n"
)


# Captured the same way on 2026-11-20 for a 1 arcsec cone at RA 150.3,
# Dec +2.3 deg that holds no VLASS component (the real columns give an empty
# TableList there). ``RENAMED_COLUMNS_VOTABLE`` requests every VLASS column
# with an ``x`` appended (a full column rename): VizieR warns each is unknown
# in ``comp`` and ignores the constraints. ``UNKNOWN_CONSTRAINT_VOTABLE`` uses
# the real columns but constrains ``MainSamplx``: VizieR warns
# ``Bad col/cst "MainSamplx==1", table: J/ApJS/255/30/comp`` and ignores it.
# Both are HTTP 200 with no TABLE and no Error INFO.

RENAMED_COLUMNS_STATUS = 200
RENAMED_COLUMNS_VOTABLE = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
    b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
    b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
    b" <DESCRIPTION>\n"
    b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
    b"    Date: 2026-11-20T06:37:26 [V7.6.1]\n"
    b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
    b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
    b" </DESCRIPTION>\n"
    b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
    b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
    b'<INFO name="request_date" value="2026-11-20T06:37:26">  Query execution date</INFO>\n'
    b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=J/ApJS/255/30&amp;-out.max=unlimited&amp;-out=RAJ2000x,DEJ2000x,Ftotx,DCMajx,DCMinx,DCPAx,DupFlagx,MainSamplex&amp;Ftotx=&amp;gt;=2.5&amp;DupFlagx==0,1&amp;MainSamplex==1&amp;-c=150.30000622+2.29999507&amp;-c.rs=1.0&amp;">  Full request URL (POST)</INFO>\n'
    b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
    b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
    b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"\n"
    b"<INFO name=\"Warning\" value=\"Column 'RAJ2000x' unknown in 'J/ApJS/255/30/comp'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DEJ2000x' unknown in 'J/ApJS/255/30/comp'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'Ftotx' unknown in 'J/ApJS/255/30/comp'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCMajx' unknown in 'J/ApJS/255/30/comp'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCMinx' unknown in 'J/ApJS/255/30/comp'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCPAx' unknown in 'J/ApJS/255/30/comp'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DupFlagx' unknown in 'J/ApJS/255/30/comp'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'MainSamplex' unknown in 'J/ApJS/255/30/comp'\"/>\n"
    b'<INFO name="Warning" value="Bad col/cst &quot;Ftotx=&gt;=2.5&quot;, table: J/ApJS/255/30/comp"/>\n'
    b'<INFO name="Warning" value="Bad col/cst &quot;DupFlagx==0,1&quot;, table: J/ApJS/255/30/comp"/>\n'
    b'<INFO name="Warning" value="Bad col/cst &quot;MainSamplex==1&quot;, table: J/ApJS/255/30/comp"/>\n'
    b"<INFO name=\"Warning\" value=\"Column 'RAJ2000x' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DEJ2000x' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'Ftotx' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCMajx' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCMinx' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCPAx' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DupFlagx' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'MainSamplex' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b'<INFO name="Warning" value="Bad col/cst &quot;Ftotx=&gt;=2.5&quot;, table: J/ApJS/255/30/subtile"/>\n'
    b'<INFO name="Warning" value="Bad col/cst &quot;DupFlagx==0,1&quot;, table: J/ApJS/255/30/subtile"/>\n'
    b'<INFO name="Warning" value="Bad col/cst &quot;MainSamplex==1&quot;, table: J/ApJS/255/30/subtile"/>\n'
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"</VOTABLE>\n"
)

UNKNOWN_CONSTRAINT_STATUS = 200
UNKNOWN_CONSTRAINT_VOTABLE = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
    b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
    b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
    b" <DESCRIPTION>\n"
    b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
    b"    Date: 2026-11-20T06:37:27 [V7.6.1]\n"
    b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
    b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
    b" </DESCRIPTION>\n"
    b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
    b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
    b'<INFO name="request_date" value="2026-11-20T06:37:27">  Query execution date</INFO>\n'
    b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=J/ApJS/255/30&amp;-out.max=unlimited&amp;-out=RAJ2000,DEJ2000,Ftot,DCMaj,DCMin,DCPA,DupFlag,MainSample&amp;Ftot=&amp;gt;=2.5&amp;DupFlag==0,1&amp;MainSamplx==1&amp;-c=150.30000622+2.29999507&amp;-c.rs=1.0&amp;">  Full request URL (POST)</INFO>\n'
    b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
    b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
    b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"\n"
    b'<INFO name="Warning" value="Bad col/cst &quot;MainSamplx==1&quot;, table: J/ApJS/255/30/comp"/>\n'
    b"<INFO name=\"Warning\" value=\"Column 'RAJ2000' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DEJ2000' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'Ftot' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCMaj' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCMin' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DCPA' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'DupFlag' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b"<INFO name=\"Warning\" value=\"Column 'MainSample' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
    b'<INFO name="Warning" value="Bad col/cst &quot;Ftot=&gt;=2.5&quot;, table: J/ApJS/255/30/subtile"/>\n'
    b'<INFO name="Warning" value="Bad col/cst &quot;DupFlag==0,1&quot;, table: J/ApJS/255/30/subtile"/>\n'
    b'<INFO name="Warning" value="Bad col/cst &quot;MainSamplx==1&quot;, table: J/ApJS/255/30/subtile"/>\n'
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"</VOTABLE>\n"
)


# Captured the same way during an outage of the mirror's NVSS database, for
# NVSS (``VIII/65``) in a 0.51 deg cone at RA 150, Dec +2 deg with
# ``S1.4 >= 1000000.0`` mJy: HTTP 200, no TABLE, and ``INFO`` elements named
# ``Error`` ("Postgres connect error", "No server is available for
# connection"). astroquery parses it to an empty TableList.

NVSS_OUTAGE_STATUS = 200
NVSS_OUTAGE_VOTABLE = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
    b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
    b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
    b" <DESCRIPTION>\n"
    b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
    b"    Date: 2026-11-20T06:42:32 [V7.6.1]\n"
    b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
    b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
    b" </DESCRIPTION>\n"
    b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
    b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
    b'<INFO name="request_date" value="2026-11-20T06:42:32">  Query execution date</INFO>\n'
    b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=VIII/65&amp;-out.max=unlimited&amp;-out=RAJ2000,DEJ2000,S1.4,MajAxis,MinAxis,PA&amp;S1.4=&amp;gt;=1000000.0&amp;-c=150.00000624+1.99999505&amp;-c.rd=0.51&amp;">  Full request URL (POST)</INFO>\n'
    b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
    b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
    b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"\n"
    b'<INFO name="Error" value=" "/>\n'
    b'<INFO name="Error" value=" -- no connection"/>\n'
    b'<INFO name="Error" value=" Report from: stdb_pg,     Status: STDB_ERR "/>\n'
    b'<INFO name="Error" value="Postgres connect error"/>\n'
    b'<INFO name="Error" value=" "/>\n'
    b'<INFO name="Error" value=" -- no connection"/>\n'
    b'<INFO name="Error" value=" Report from: stdb_pg_conn,     Status: STDB_ERR "/>\n'
    b'<INFO name="Error" value="Couldn\'t connect with server"/>\n'
    b'<INFO name="Error" value=" "/>\n'
    b'<INFO name="Error" value=" -- no connection"/>\n'
    b'<INFO name="Error" value=" Report from: stdb_conn_dbms,     Status: STDB_ERR "/>\n'
    b'<INFO name="Error" value="No server is available for connection"/>\n'
    b'<INFO name="Error" value=" "/>\n'
    b'<INFO name="Error" value=" -- no connection"/>\n'
    b'<INFO name="Error" value=" Report from: stdb_pg,     Status: STDB_ERR "/>\n'
    b'<INFO name="Error" value="Postgres connect error"/>\n'
    b'<INFO name="Error" value=" "/>\n'
    b'<INFO name="Error" value=" -- no connection"/>\n'
    b'<INFO name="Error" value=" Report from: stdb_pg_conn,     Status: STDB_ERR "/>\n'
    b'<INFO name="Error" value="Couldn\'t connect with server"/>\n'
    b'<INFO name="Error" value=" "/>\n'
    b'<INFO name="Error" value=" -- no connection"/>\n'
    b'<INFO name="Error" value=" Report from: stdb_conn_dbms,     Status: STDB_ERR "/>\n'
    b'<INFO name="Error" value="No server is available for connection"/>\n'
    b'<INFO name="QUERY_STATUS" value="ERROR">\n'
    b"\n"
    b" -- no connection\n"
    b" Report from: stdb_pg,     Status: STDB_ERR\n"
    b"Postgres connect error\n"
    b"\n"
    b" -- no connection\n"
    b" Report from: stdb_pg_conn,     Status: STDB_ERR\n"
    b"Couldn't connect with server\n"
    b"\n"
    b" -- no connection\n"
    b" Report from: stdb_conn_dbms,     Status: STDB_ERR\n"
    b"No server is available for connection\n"
    b"\n"
    b" -- no connection\n"
    b" Report from: stdb_pg,     Status: STDB_ERR\n"
    b"Postgres connect error\n"
    b"\n"
    b" -- no connection\n"
    b" Report from: stdb_pg_conn,     Status: STDB_ERR\n"
    b"Couldn't connect with server\n"
    b"\n"
    b" -- no connection\n"
    b" Report from: stdb_conn_dbms,     Status: STDB_ERR\n"
    b"No server is available for connection\n"
    b"</INFO>\n"
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"</VOTABLE>\n"
)


# The same NVSS query (0.53 deg cone) once the database was back: HTTP 200,
# no TABLE and no Warning or Error INFO -- a genuine empty answer of a
# single-table catalogue.

NVSS_EMPTY_STATUS = 200
NVSS_EMPTY_VOTABLE = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
    b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
    b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
    b" <DESCRIPTION>\n"
    b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
    b"    Date: 2026-11-20T06:43:25 [V7.6.1]\n"
    b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
    b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
    b" </DESCRIPTION>\n"
    b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
    b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
    b'<INFO name="request_date" value="2026-11-20T06:43:25">  Query execution date</INFO>\n'
    b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=VIII/65&amp;-out.max=unlimited&amp;-out=RAJ2000,DEJ2000,S1.4,MajAxis,MinAxis,PA&amp;S1.4=&amp;gt;=1000000.0&amp;-c=150.00000624+1.99999505&amp;-c.rd=0.53&amp;">  Full request URL (POST)</INFO>\n'
    b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
    b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
    b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b'<INFO name="header_format" value="mini"/>\n'
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"<RESOURCE>\n"
    b"</RESOURCE>\n"
    b"</VOTABLE>\n"
)


# Answer pairs captured the same way on 2026-11-20 for one query each, sent
# once at catalogue level (``J/ApJS/255/30``, ``VIII/97``, ``VIII/1``: the
# request before every registry entry named its table) and once at table
# level (``vizier_table``: the request the loader sends now). Each maps the
# requested identifier to ``(status, body)``. At table level every answer is
# HTTP 200 with no TABLE, no warning and no error.

# vlass: 1 deg cone at RA 150, Dec +2 deg, Ftot >= 1e6 mJy with the default row rules. The catalogue-level answer carries 3 field-less rows of the sibling table J/ApJS/255/30/subtile (its constraints were ignored there); astroquery parses it to an empty TableList.
VLASS_1DEG_ANSWERS = {
    "J/ApJS/255/30": (
        200,
        (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
            b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
            b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
            b" <DESCRIPTION>\n"
            b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
            b"    Date: 2026-11-20T07:13:50 [V7.6.1]\n"
            b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
            b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
            b" </DESCRIPTION>\n"
            b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
            b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
            b'<INFO name="request_date" value="2026-11-20T07:13:50">  Query execution date</INFO>\n'
            b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=J/ApJS/255/30&amp;-out.max=unlimited&amp;-out=RAJ2000,DEJ2000,Ftot,DCMaj,DCMin,DCPA,DupFlag,MainSample&amp;Ftot=&amp;gt;=1000000.0&amp;DupFlag==0,1&amp;MainSample==1&amp;-c=150.00000624+1.99999505&amp;-c.rd=1.0&amp;">  Full request URL (POST)</INFO>\n'
            b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
            b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
            b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b"\n"
            b'<RESOURCE ID="yCat_22550030" name="J/ApJS/255/30" type="results">\n'
            b'  <DESCRIPTION>VLASS QL Ep.1 Catalog, CIRADA version (Gordon+, 2021)</DESCRIPTION>  <INFO name="ivoid" value="ivo://cds.vizier/j/apjs/255/30">    IVOID of underlying data collection  </INFO>\n'
            b'  <INFO name="data_ivoid" value="ivo://cds.vizier/j/apjs/255/30">    IVOID of underlying data collection  </INFO>\n'
            b'  <INFO name="creator" value="Gordon Y.A.">    First author or institution  </INFO>\n'
            b'  <INFO name="cites" value="bibcode:2021ApJS..255...30G">    Article or Data origin sources  </INFO>\n'
            b'  <INFO name="journal" value="ApJS">    Journal name  </INFO>\n'
            b'  <INFO name="original_date" value="2021">    Year of the article publication  </INFO>\n'
            b'  <INFO name="reference_url" value="https://cdsarc.cds.unistra.fr/viz-bin/cat/J/ApJS/255/30">    Dataset landing page  </INFO>\n'
            b'  <INFO name="citation" value="doi:10.26093/cds/vizier.22550030">    Dataset identifier that can be used for citation  </INFO>\n'
            b'  <INFO name="publication_date" value="2022-02-09">    Date of first publication in the data centre  </INFO>\n'
            b'  <INFO name="rights_uri" value="https://cds.unistra.fr/vizier-org/licences_vizier.html">    Licence URI  </INFO>\n'
            b"\n"
            b'  <COOSYS ID="J2000" system="eq_FK5" equinox="J2000"/>\n'
            b'  <COOSYS ID="B0" system="eq_FK4" equinox="B0"/>\n'
            b'  <TABLE ID="J_ApJS_255_30_subtile" name="J/ApJS/255/30/subtile">\n'
            b"    <DESCRIPTION>Subtile metadata</DESCRIPTION>\n"
            b"    <!-- Definitions of GROUPs and FIELDs -->\n"
            b"<DATA><TABLEDATA>\n"
            b"<TR></TR>\n"
            b"<TR></TR>\n"
            b"<TR></TR>\n"
            b"</TABLEDATA></DATA>\n"
            b'<INFO name="matches" value="3">matching records</INFO>\n'
            b"\n"
            b"<INFO name=\"Warning\" value=\"Column 'RAJ2000' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
            b"<INFO name=\"Warning\" value=\"Column 'DEJ2000' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
            b"<INFO name=\"Warning\" value=\"Column 'Ftot' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
            b"<INFO name=\"Warning\" value=\"Column 'DCMaj' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
            b"<INFO name=\"Warning\" value=\"Column 'DCMin' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
            b"<INFO name=\"Warning\" value=\"Column 'DCPA' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
            b"<INFO name=\"Warning\" value=\"Column 'DupFlag' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
            b"<INFO name=\"Warning\" value=\"Column 'MainSample' unknown in 'J/ApJS/255/30/subtile'\"/>\n"
            b'<INFO name="Warning" value="Bad col/cst &quot;Ftot=&gt;=1000000.0&quot;, table: J/ApJS/255/30/subtile"/>\n'
            b'<INFO name="Warning" value="Bad col/cst &quot;DupFlag==0,1&quot;, table: J/ApJS/255/30/subtile"/>\n'
            b'<INFO name="Warning" value="Bad col/cst &quot;MainSample==1&quot;, table: J/ApJS/255/30/subtile"/>\n'
            b"  </TABLE>\n"
            b"</RESOURCE>\n"
            b"</VOTABLE>\n"
        ),
    ),
    "J/ApJS/255/30/comp": (
        200,
        (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
            b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
            b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
            b" <DESCRIPTION>\n"
            b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
            b"    Date: 2026-11-20T07:13:51 [V7.6.1]\n"
            b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
            b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
            b" </DESCRIPTION>\n"
            b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
            b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
            b'<INFO name="request_date" value="2026-11-20T07:13:51">  Query execution date</INFO>\n'
            b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=J/ApJS/255/30/comp&amp;-out.max=unlimited&amp;-out=RAJ2000,DEJ2000,Ftot,DCMaj,DCMin,DCPA,DupFlag,MainSample&amp;Ftot=&amp;gt;=1000000.0&amp;DupFlag==0,1&amp;MainSample==1&amp;-c=150.00000624+1.99999505&amp;-c.rd=1.0&amp;">  Full request URL (POST)</INFO>\n'
            b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
            b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
            b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b"<RESOURCE>\n"
            b"</RESOURCE>\n"
            b"<RESOURCE>\n"
            b"</RESOURCE>\n"
            b"</VOTABLE>\n"
        ),
    ),
}

# vlssr: max_rows=5 with no region, Sp >= 1e6 Jy. The catalogue-level answer carries 5 rows of the sibling table VIII/97/table1; astroquery parses it to an empty TableList.
VLSSR_MAX_ROWS_ANSWERS = {
    "VIII/97": (
        200,
        (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
            b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
            b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
            b" <DESCRIPTION>\n"
            b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
            b"    Date: 2026-11-20T07:13:51 [V7.6.1]\n"
            b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
            b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
            b" </DESCRIPTION>\n"
            b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
            b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
            b'<INFO name="request_date" value="2026-11-20T07:13:51">  Query execution date</INFO>\n'
            b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=VIII/97&amp;-out.max=5&amp;-out=RAJ2000,DEJ2000,Sp&amp;Sp=&amp;gt;=1000000.0&amp;">  Full request URL (POST)</INFO>\n'
            b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
            b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
            b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b"\n"
            b'<RESOURCE ID="yCat_8097" name="VIII/97" type="results">\n'
            b'  <DESCRIPTION>74MHz VLA Low-frequency Sky Survey Redux (VLSSr) (Lane+, 2014)</DESCRIPTION>  <INFO name="ivoid" value="ivo://cds.vizier/viii/97">    IVOID of underlying data collection  </INFO>\n'
            b'  <INFO name="data_ivoid" value="ivo://cds.vizier/viii/97">    IVOID of underlying data collection  </INFO>\n'
            b'  <INFO name="creator" value="Lane W.M.">    First author or institution  </INFO>\n'
            b'  <INFO name="cites" value="bibcode:2014MNRAS.440..327L">    Article or Data origin sources  </INFO>\n'
            b'  <INFO name="journal" value="MNRA">    Journal name  </INFO>\n'
            b'  <INFO name="original_date" value="2014">    Year of the article publication  </INFO>\n'
            b'  <INFO name="reference_url" value="https://cdsarc.cds.unistra.fr/viz-bin/cat/VIII/97">    Dataset landing page  </INFO>\n'
            b'  <INFO name="publication_date" value="2017-07-10">    Date of first publication in the data centre  </INFO>\n'
            b'  <INFO name="rights_uri" value="https://cds.unistra.fr/vizier-org/licences_vizier.html">    Licence URI  </INFO>\n'
            b"\n"
            b'  <COOSYS ID="J2000" system="eq_FK5" equinox="J2000"/>\n'
            b'  <TABLE ID="VIII_97_table1" name="VIII/97/table1">\n'
            b"    <DESCRIPTION>List of each pointing</DESCRIPTION>\n"
            b"    <!-- Definitions of GROUPs and FIELDs -->\n"
            b"<DATA><TABLEDATA>\n"
            b"<TR></TR>\n"
            b"<TR></TR>\n"
            b"<TR></TR>\n"
            b"<TR></TR>\n"
            b"<TR></TR>\n"
            b"</TABLEDATA></DATA>\n"
            b'<INFO name="matches" value="5">matching records</INFO>\n'
            b"\n"
            b"<INFO name=\"Warning\" value=\"Column 'RAJ2000' unknown in 'VIII/97/table1'\"/>\n"
            b"<INFO name=\"Warning\" value=\"Column 'DEJ2000' unknown in 'VIII/97/table1'\"/>\n"
            b"<INFO name=\"Warning\" value=\"Column 'Sp' unknown in 'VIII/97/table1'\"/>\n"
            b'<INFO name="Warning" value="Bad col/cst &quot;Sp=&gt;=1000000.0&quot;, table: VIII/97/table1"/>\n'
            b'<INFO name="Warning" value="truncated result (maxtup=5)"/><INFO name="QUERY_STATUS" value="OVERFLOW"> value="truncated result (maxtup=5)"</INFO>\n'
            b"\n"
            b"  </TABLE>\n"
            b"</RESOURCE>\n"
            b"</VOTABLE>\n"
        ),
    ),
    "VIII/97/catalog": (
        200,
        (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
            b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
            b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
            b" <DESCRIPTION>\n"
            b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
            b"    Date: 2026-11-20T07:13:51 [V7.6.1]\n"
            b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
            b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
            b" </DESCRIPTION>\n"
            b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
            b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
            b'<INFO name="request_date" value="2026-11-20T07:13:51">  Query execution date</INFO>\n'
            b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=VIII/97/catalog&amp;-out.max=5&amp;-out=RAJ2000,DEJ2000,Sp&amp;Sp=&amp;gt;=1000000.0&amp;">  Full request URL (POST)</INFO>\n'
            b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
            b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
            b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b"<RESOURCE>\n"
            b"</RESOURCE>\n"
            b"<RESOURCE>\n"
            b"</RESOURCE>\n"
            b"</VOTABLE>\n"
        ),
    ),
}

# 3c: 3 deg cone at RA 187.2779154, Dec +2.0523883 deg, S178MHz >= 1e6 Jy. The catalogue-level answer holds one row of the sibling table VIII/1A/3c, which astroquery parses into a one-row table; the loader's table VIII/1A/3cr has none.
THREE_C_3DEG_ANSWERS = {
    "VIII/1": (
        200,
        (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
            b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
            b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
            b" <DESCRIPTION>\n"
            b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
            b"    Date: 2026-11-20T07:13:52 [V7.6.1]\n"
            b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
            b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
            b" </DESCRIPTION>\n"
            b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
            b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
            b'<INFO name="request_date" value="2026-11-20T07:13:52">  Query execution date</INFO>\n'
            b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=VIII/1&amp;-out.max=unlimited&amp;-out=RA1950,DE1950,S178MHz&amp;S178MHz=&amp;gt;=1000000.0&amp;-c=187.27792155+2.05238649&amp;-c.rd=3.0&amp;">  Full request URL (POST)</INFO>\n'
            b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
            b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
            b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b"\n"
            b'<RESOURCE ID="yCat_8001" name="VIII/1A" type="results">\n'
            b'  <DESCRIPTION>The 3C and 3CR Catalogues (Edge+ 1959-1962)</DESCRIPTION>  <INFO name="ivoid" value="ivo://cds.vizier/viii/1a">    IVOID of underlying data collection  </INFO>\n'
            b'  <INFO name="data_ivoid" value="ivo://cds.vizier/viii/1a">    IVOID of underlying data collection  </INFO>\n'
            b'  <INFO name="creator" value="Edge D.O.">    First author or institution  </INFO>\n'
            b'  <INFO name="cites" value="bibcode:1959MmRAS..68...37E">    Article or Data origin sources  </INFO>\n'
            b'  <INFO name="journal" value="MmRA">    Journal name  </INFO>\n'
            b'  <INFO name="original_date" value="1959">    Year of the article publication  </INFO>\n'
            b'  <INFO name="reference_url" value="https://cdsarc.cds.unistra.fr/viz-bin/cat/VIII/1A">    Dataset landing page  </INFO>\n'
            b'  <INFO name="publication_date" value="2012-09-24">    Date of first publication in the data centre  </INFO>\n'
            b'  <INFO name="rights_uri" value="https://cds.unistra.fr/vizier-org/licences_vizier.html">    Licence URI  </INFO>\n'
            b"\n"
            b'  <COOSYS ID="B1950" system="eq_FK4" equinox="B1950"/>\n'
            b'  <TABLE ID="VIII_1A_3c" name="VIII/1A/3c">\n'
            b"    <DESCRIPTION>3C catalog of radio sources (1959)</DESCRIPTION>\n"
            b"    <!-- RowName: ${3C} -->\n"
            b"    <!-- Definitions of GROUPs and FIELDs -->\n"
            b"<!--The precision of the computed positions has been increased compared to the original positions-->\n"
            b'    <FIELD name="RA1950" ucd="POS_EQ_RA_MAIN" ref="B1950" datatype="char" arraysize="10" xtype="hms">\n'
            b"      <DESCRIPTION>Right ascension (1950.0)</DESCRIPTION>\n"
            b"    </FIELD>\n"
            b'    <FIELD name="DE1950" ucd="POS_EQ_DEC_MAIN" ref="B1950" datatype="char" arraysize="8" xtype="dms">\n'
            b"      <DESCRIPTION>Declination (1950.0)</DESCRIPTION>\n"
            b"    </FIELD>\n"
            b"<DATA><TABLEDATA>\n"
            b"<TR><TD>12 26 44.0</TD><TD>+02 22.0</TD></TR>\n"
            b"</TABLEDATA></DATA>\n"
            b'<INFO name="matches" value="1">matching records</INFO>\n'
            b"\n"
            b"<INFO name=\"Warning\" value=\"Column 'S178MHz' unknown in 'VIII/1A/3c'\"/>\n"
            b'<INFO name="Warning" value="Bad col/cst &quot;S178MHz=&gt;=1000000.0&quot;, table: VIII/1A/3c"/>\n'
            b"  </TABLE>\n"
            b"</RESOURCE>\n"
            b"</VOTABLE>\n"
        ),
    ),
    "VIII/1A/3cr": (
        200,
        (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<VOTABLE version="1.4" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
            b'  xmlns="http://www.ivoa.net/xml/VOTable/v1.3"\n'
            b'  xsi:schemaLocation="http://www.ivoa.net/xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/v1.3">\n'
            b" <DESCRIPTION>\n"
            b"   VizieR Astronomical Server vizier.cfa.harvard.edu\n"
            b"    Date: 2026-11-20T07:13:52 [V7.6.1]\n"
            b"   Explanations and Statistics of UCDs:\t\t\tSee LINK below\n"
            b"   In case of problem, please report to:\tcds-question@unistra.fr\n"
            b" </DESCRIPTION>\n"
            b"<!-- VOTable description at http://www.ivoa.net/Documents/latest/VOT.html -->\n"
            b'<INFO name="service_protocol" value="ASU">  IVOID of the protocol through which the data was retrieved</INFO>\n'
            b'<INFO name="request_date" value="2026-11-20T07:13:52">  Query execution date</INFO>\n'
            b'<INFO name="request" value="https://vizier.cfa.harvard.edu/viz-bin/votable?-oc.form=d&amp;-source=VIII/1A/3cr&amp;-out.max=unlimited&amp;-out=RA1950,DE1950,S178MHz&amp;S178MHz=&amp;gt;=1000000.0&amp;-c=187.27792155+2.05238649&amp;-c.rd=3.0&amp;">  Full request URL (POST)</INFO>\n'
            b'<INFO name="contact" value="cds-question@unistra.fr">  Email or URL to contact publisher</INFO>\n'
            b'<INFO name="server_software" value="VizieR/7.6.1">  Software version</INFO>\n'
            b'<INFO name="publisher" value="CDS">  Data centre that produced the VOTable</INFO>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b'<INFO name="header_format" value="mini"/>\n'
            b"<RESOURCE>\n"
            b"</RESOURCE>\n"
            b"<RESOURCE>\n"
            b"</RESOURCE>\n"
            b"</VOTABLE>\n"
        ),
    ),
}

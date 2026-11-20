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

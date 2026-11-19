"""Parse full PrimeTime coverage without hiding unexplained exceptions."""
import re
import math


def spef_header_problems(raw,temperature):
    """Check physical units and the temperature actually reported by StarRC."""
    problems=[]
    if '*SPEF'not in raw:problems.append('missing SPEF header')
    for field,expected,units in (
        ('C_UNIT',1e-12,{'F':1.,'PF':1e-12,'FF':1e-15}),
        ('T_UNIT',1e-9,{'S':1.,'NS':1e-9,'PS':1e-12,'FS':1e-15})):
        matches=re.findall(r'^\*'+field+r'\s+([\d.eE+-]+)\s+(\w+)\s*$',raw,re.M)
        if len(matches)!=1 or matches[0][1].upper()not in units:
            problems.append('missing or unsupported SPEF '+field);continue
        value,unit=matches[0]
        if not math.isclose(float(value)*units[unit.upper()],expected,rel_tol=1e-12,abs_tol=0):
            problems.append('wrong physical SPEF '+field)
    values=re.findall(r'^//\s*OPERATING_TEMPERATURE\s+([-+\d.eE]+)\s*$',raw,re.M)
    if len(values)!=1 or float(values[0])!=temperature:
        problems.append('SPEF operating temperature differs from requested extraction')
    return problems


def starrc_warning_problems(raw):
    # Partition reduction, single-corner runtime and name escaping are
    # recorded advisories. Geometry, connectivity and ignored settings fail.
    allowed={'SX-0203','SX-3552','SX-3860'}
    problems=[]
    for block in re.findall(r'(?ms)^WARNING:.*?(?=^\S|\Z)',raw):
        codes=re.findall(r'\((SX-\d+)\)',block)
        # StarRC's derived mask layers carry color. Physical connectivity
        # belongs to M0–M3 themselves. SX-1851 remains fatal for conductors.
        if codes==['SX-1851']and re.fullmatch(
            r'WARNING: Layer "M[0-3]_mask[12]" has no connections\. \(SX-1851\)',block.splitlines()[0]):
            continue
        if len(codes)!=1 or codes[0]not in allowed:
            problems.append('unexplained StarRC warning: '+(' '.join(codes)or block.splitlines()[0]))
    if re.search(r'(?i)ignoring operating_temperature',raw):problems.append('StarRC ignored the requested temperature')
    return problems


def spef_network_counts(lines):
    counts=dict(nets=0,resistors=0,pin_connections=0)
    section=''
    for line in lines:
        line=line.strip()
        if line.startswith('*D_NET '):counts['nets']+=1;section=''
        elif line=='*RES':section='resistors'
        elif line=='*CONN':section='pins'
        elif section=='pins'and line.startswith(('*I ','*P ')):counts['pin_connections']+=1
        elif section=='pins'and line.startswith('*N '):continue
        elif line.startswith('*'):section=''
        elif section=='resistors'and len(line.split())>=4 and line.split()[0].isdigit():counts['resistors']+=1
    return counts


def annotation_problems(raw):
    if re.search(r'(?im)^\s*Warning:',raw):
        return ['PrimeTime reported a parasitic annotation warning']
    rows=re.findall(r'^\s*- Pin to pin nets\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|',raw,re.M)
    if len(rows)!=2:
        return ['Missing internal or boundary parasitic annotation counts']
    counts=[tuple(map(int,row))for row in rows]
    if any(total!=lumped+pi+network+missing or missing
           for total,lumped,pi,network,missing in counts):
        return ['Unannotated pin-to-pin nets or inconsistent parasitic annotation counts']
    if not sum(network for _,_,_,network,_ in counts):
        return ['No annotated resistive networks']
    return []


def check_timing_problems(raw, fixed_slew_ports):
    """Account for explicitly modeled block inputs in the original PT report."""
    explained=[]
    pattern=(r'^Warning: There are (\d+) ports with parasitics but with no driving cell\.\n'
             r'\s*\nPorts\n-+\n(.*?)(?=^Information: Checking |\Z)')
    reports=list(re.finditer(pattern,raw,re.M|re.S))
    if len(reports)==1:
        report=reports[0]
        ports=report[2].split()
        if len(ports)==len(set(ports))==int(report[1]) and set(ports)<=fixed_slew_ports:
            explained=ports
            raw=raw[:report.start()]+raw[report.end():]
    problems=['unexplained check_timing warning']if re.search(r'(?im)^\s*Warning:',raw)else[]
    return problems,explained


def timing_violation_totals(raw):
    """Read the design-wide TNS and endpoint counts in report_global_timing."""
    totals={}
    for name,delay in (('Setup','max'),('Hold','min')):
        if re.search(r'^No '+name.lower()+r' violations found\.$',raw,re.M):
            totals[delay]=(0.0,0)
            continue
        table=re.search(r'^'+name+r' violations\s*\n(.+?)(?=^\s*\n|\Z)',raw,re.M|re.S)
        if not table:continue
        tns=re.search(r'^TNS\s+([-+\d.eE]+)\b',table[1],re.M)
        count=re.search(r'^NUM\s+(\d+)\b',table[1],re.M)
        if tns and count:totals[delay]=(float(tns[1]),int(count[1]))
    return totals


def coverage_problems(raw,async_holds=(),reset_assertions=(),reset_pulses=()):
    table=re.findall(r'^\s*(\w+)\s+(\d+)\s+(\d+)\s*\([^)]*\)\s+(\d+)\s*\([^)]*\)\s+(\d+)\s*\([^)]*\)',raw,re.M)
    if not table:return ['missing timing coverage table'],[]
    problems=[];explained=[]
    if any(int(violated)for _,_,_,violated,_ in table):problems.append('violated timing coverage checks')
    if any(int(total)!=int(met)+int(violated)+int(untested)for _,total,met,violated,untested in table):
        problems.append('inconsistent timing coverage denominator')
    if not sum(int(total)for _,total,_,_,_ in table):problems.append('empty timing coverage denominator')
    details=[]
    # PT versions can include a Clock column between Related Pin and Check
    # Type. Check type, status and reason remain the final three columns.
    for line in raw.splitlines():
        fields=line.split()
        if len(fields)>=5 and fields[-2]=='untested':
            kinds=[field for field in fields[2:4]if field in {row[0]for row in table}]
            if len(kinds)==1:details.append((fields[0],kinds[0],fields[-1]))
    if len(details)!=sum(int(untested)for _,_,_,_,untested in table):
        problems.append('untested check details do not match the full coverage denominator')
    for pin,kind,reason in details:
        base_pin=re.sub(r'\((?:rise|fall|high|low)\)$','',pin)
        allowed=reason in('constant_disabled','cond_default_arc')
        if reason=='false_paths':
            allowed=(kind=='hold'and base_pin in async_holds)or(kind in('recovery','removal')and base_pin in reset_assertions)
        dynamic_pulse=(kind=='min_pulse_width'and reason=='no_clock'and base_pin in reset_pulses)
        if allowed or dynamic_pulse:
            item=dict(pin=pin,check=kind,reason=reason)
            if dynamic_pulse:item['required_dynamic_check']='reset_pulse_width_sdf'
            explained.append(item)
        else:problems.append('unexplained untested check: '+pin+' '+kind+' '+reason)
    return problems,explained

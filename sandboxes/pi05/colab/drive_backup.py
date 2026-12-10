"""Upload step-labelled checkpoint archives and verify Google's server checksum."""
import hashlib
import json
from pathlib import Path
import re
import ssl
import tarfile
import time


def resumable_upload(request, max_transport_retries=8, sleep=time.sleep):
    """Retry interrupted chunks on the same resumable upload/session.

    Google HttpRequest marks interrupted transfers as in-error; its next call
    queries the server-confirmed offset before sending more bytes.
    Certificate, permission and checksum failures are deliberately not retried.
    """
    response, failures = None, 0
    while response is None:
        try:
            _, response = request.next_chunk(num_retries=5)
            failures = 0
        except (ssl.SSLEOFError, ssl.SSLZeroReturnError, ConnectionError, TimeoutError) as exc:
            if failures >= max_transport_retries: raise
            failures += 1
            transport = getattr(request.http, 'http', request.http)
            if hasattr(transport, 'close'): transport.close()
            delay = min(60, 2 ** failures)
            print(json.dumps({'event':'drive_upload_transport_retry', 'retry':failures,
                'error_type':type(exc).__name__, 'delay_seconds':delay,
                'confirmed_bytes':getattr(request, 'resumable_progress', None)}), flush=True)
            sleep(delay)
    return response


def digest(path, algorithm='sha256'):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def checkpoint_archive(directory, step):
    directory = Path(directory)
    manifest = {str(p.relative_to(directory)): digest(p)
                for p in sorted(directory.rglob('*'))
                if p.is_file() and p.name != 'BACKUP_COMPLETE.json'}
    required = {'pretrained_model/model.safetensors',
                'training_state/optimizer_state.safetensors',
                'training_state/training_step.json'}
    if not required <= manifest.keys():
        raise ValueError('Checkpoint lacks model/optimizer/step files')
    actual = json.loads((directory/'training_state/training_step.json').read_text())['step']
    if actual != step:
        raise ValueError('Checkpoint step differs from archive name')
    (directory/'BACKUP_COMPLETE.json').write_text(json.dumps(manifest, indent=2)+'\n')
    name = f'checkpoint_step_{step:06d}'
    archive = directory.parent/(name+'.tar')
    with tarfile.open(archive, 'w') as stream:
        stream.add(directory, arcname=name)
    return archive


class VerifiedDriveStore:
    def __init__(self, parent_id, run_id, api=None, media_factory=None):
        if api is None:
            import google.auth
            from googleapiclient.discovery import build
            credentials, _ = google.auth.default()
            api = build('drive', 'v3', credentials=credentials, cache_discovery=False)
        if media_factory is None:
            from googleapiclient.http import MediaFileUpload
            media_factory = MediaFileUpload
        self.api, self.media_factory, self.run_id = api, media_factory, run_id
        parent = api.files().get(fileId=parent_id, fields='id,name,mimeType,ownedByMe,trashed').execute()
        if parent['mimeType'] != 'application/vnd.google-apps.folder' or not parent.get('ownedByMe') or parent.get('trashed'):
            raise ValueError('Backup parent must be an existing owned model folder')
        self.folder_id = api.files().create(body={
            'name':run_id, 'mimeType':'application/vnd.google-apps.folder', 'parents':[parent_id],
            'appProperties':{'managed_by':'so101-forge-pi05','run_id':run_id}}, fields='id').execute()['id']

    def upload(self, path, name=None):
        path = Path(path); name = name or path.name
        expected_md5 = digest(path, 'md5'); expected_sha256 = digest(path)
        body = {'name':name+'.uploading', 'parents':[self.folder_id],
                'appProperties':{'managed_by':'so101-forge-pi05','run_id':self.run_id}}
        media = self.media_factory(str(path), mimetype='application/octet-stream',
                                   chunksize=64*1024**2, resumable=True)
        request = self.api.files().create(body=body, media_body=media, fields='id')
        response = resumable_upload(request)
        identity = response['id']
        metadata = self.api.files().get(fileId=identity,
                                        fields='id,name,size,md5Checksum,parents,ownedByMe').execute()
        if (metadata.get('md5Checksum') != expected_md5 or int(metadata.get('size', -1)) != path.stat().st_size
                or metadata.get('parents') != [self.folder_id] or not metadata.get('ownedByMe')):
            raise ValueError('Google server checksum/size/parent mismatch; prior backups retained')
        self.api.files().update(fileId=identity, body={
            'name':name, 'appProperties':{'managed_by':'so101-forge-pi05', 'run_id':self.run_id,
                                         'verified_sha256':expected_sha256}}, fields='id,name').execute()
        return {'file_id':identity, 'name':name, 'bytes':path.stat().st_size,
                'md5':expected_md5, 'sha256':expected_sha256,
                'server_verified':True, 'url':f'https://drive.google.com/file/d/{identity}/view'}

    def checkpoint(self, directory, step):
        archive = checkpoint_archive(directory, step)
        result = self.upload(archive)
        archive.unlink()  # Local intermediate only, after verified server upload.
        return result

    def prune(self, keep_ids):
        """Permanently remove only this managed run's obsolete checkpoint archives."""
        token = None
        while True:
            result = self.api.files().list(q=f"'{self.folder_id}' in parents and trashed = false",
                fields='nextPageToken,files(id,name,parents,ownedByMe,appProperties)',
                pageSize=1000, pageToken=token).execute()
            for item in result.get('files', []):
                props = item.get('appProperties', {})
                if (item['id'] not in keep_ids and item.get('ownedByMe')
                    and item.get('parents') == [self.folder_id]
                    and props.get('managed_by') == 'so101-forge-pi05'
                    and props.get('run_id') == self.run_id
                    and props.get('verified_sha256')
                    and re.fullmatch(r'checkpoint_step_\d{6}\.tar', item['name'])):
                    self.api.files().delete(fileId=item['id']).execute()
            token = result.get('nextPageToken')
            if not token:
                break

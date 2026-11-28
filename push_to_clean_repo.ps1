# Push Cleaned Hardening Folder to clean-deformation Repository
# Target: https://github.com/milanbpatel90-a11y/clean-deformation.git

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Push to clean-deformation Repository" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Configuration
$NEW_REPO = "https://github.com/milanbpatel90-a11y/clean-deformation.git"
$CURRENT_BRANCH = "main"

# Get current directory
$HARDENING_DIR = Get-Location
Write-Host "📁 Current directory: $HARDENING_DIR" -ForegroundColor Yellow
Write-Host ""

# Step 1: Check if we have uncommitted changes
Write-Host "[1/7] Checking git status..." -ForegroundColor Green
$status = git status --porcelain
if ($status) {
    Write-Host "⚠️  You have uncommitted changes:" -ForegroundColor Yellow
    Write-Host ""
    git status --short
    Write-Host ""
    
    $response = Read-Host "Do you want to commit these changes now? (y/n)"
    
    if ($response -eq "y" -or $response -eq "Y") {
        Write-Host ""
        Write-Host "Adding all changes to git..." -ForegroundColor Cyan
        
        # Add cleanup documentation
        git add CLEANUP_SUMMARY.md
        git add CLEAN_PROJECT_STRUCTURE.md
        git add cleanup_dead_code.py
        git add push_to_clean_repo.ps1
        
        # Add all other changes
        git add .
        
        $commitMessage = Read-Host "Enter commit message (or press Enter for default)"
        if ([string]::IsNullOrWhiteSpace($commitMessage)) {
            $commitMessage = "✨ Cleanup: Removed dead code and archived unused files"
        }
        
        Write-Host ""
        Write-Host "Committing with message: $commitMessage" -ForegroundColor Cyan
        git commit -m "$commitMessage"
        Write-Host "✅ Changes committed" -ForegroundColor Green
    } else {
        Write-Host "⚠️  Please commit your changes first, then run this script again." -ForegroundColor Yellow
        Write-Host ""
        Write-Host "Quick commands:" -ForegroundColor Cyan
        Write-Host "  git add ." -ForegroundColor White
        Write-Host "  git commit -m 'Your message'" -ForegroundColor White
        Write-Host "  ./push_to_clean_repo.ps1" -ForegroundColor White
        exit 1
    }
} else {
    Write-Host "✅ Working directory is clean" -ForegroundColor Green
}
Write-Host ""

# Step 2: Check current remotes
Write-Host "[2/7] Checking current remotes..." -ForegroundColor Green
$remotes = git remote -v
Write-Host $remotes
Write-Host ""

# Step 3: Add new remote if not exists
Write-Host "[3/7] Adding 'clean-deformation' remote..." -ForegroundColor Green
$cleanRemoteExists = git remote | Select-String -Pattern "clean-deformation"

if ($cleanRemoteExists) {
    Write-Host "⚠️  'clean-deformation' remote already exists. Updating URL..." -ForegroundColor Yellow
    git remote set-url clean-deformation $NEW_REPO
} else {
    git remote add clean-deformation $NEW_REPO
    Write-Host "✅ Added remote 'clean-deformation'" -ForegroundColor Green
}
Write-Host ""

# Step 4: Verify remote was added
Write-Host "[4/7] Verifying remotes..." -ForegroundColor Green
git remote -v
Write-Host ""

# Step 5: Fetch from new remote (to check if it exists)
Write-Host "[5/7] Fetching from clean-deformation..." -ForegroundColor Green
$fetchResult = git fetch clean-deformation 2>&1

if ($LASTEXITCODE -ne 0) {
    Write-Host "⚠️  Could not fetch from remote. The repository might be empty or you need to authenticate." -ForegroundColor Yellow
    Write-Host ""
} else {
    Write-Host "✅ Fetched from clean-deformation" -ForegroundColor Green
}
Write-Host ""

# Step 6: Push to new remote
Write-Host "[6/7] Pushing to clean-deformation..." -ForegroundColor Green
Write-Host "Command: git push clean-deformation $CURRENT_BRANCH" -ForegroundColor Cyan
Write-Host ""

$pushResponse = Read-Host "Ready to push? This will upload your cleaned code to clean-deformation repo. (y/n)"

if ($pushResponse -eq "y" -or $pushResponse -eq "Y") {
    Write-Host ""
    Write-Host "Pushing..." -ForegroundColor Cyan
    
    # Try to push
    git push clean-deformation ${CURRENT_BRANCH}
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Successfully pushed to clean-deformation!" -ForegroundColor Green
    } else {
        Write-Host "❌ Push failed. You may need to:" -ForegroundColor Red
        Write-Host "  1. Authenticate with GitHub" -ForegroundColor Yellow
        Write-Host "  2. Create the repository first on GitHub" -ForegroundColor Yellow
        Write-Host "  3. Set up SSH keys or access tokens" -ForegroundColor Yellow
        Write-Host ""
        Write-Host "Try manually:" -ForegroundColor Cyan
        Write-Host "  git push clean-deformation $CURRENT_BRANCH --set-upstream" -ForegroundColor White
        exit 1
    }
} else {
    Write-Host "⚠️  Push cancelled. Run this script again when ready." -ForegroundColor Yellow
    exit 0
}
Write-Host ""

# Step 7: Set upstream (optional)
Write-Host "[7/7] Setting upstream tracking..." -ForegroundColor Green
$upstreamResponse = Read-Host "Set 'clean-deformation' as default remote? (y/n)"

if ($upstreamResponse -eq "y" -or $upstreamResponse -eq "Y") {
    git branch --set-upstream-to=clean-deformation/$CURRENT_BRANCH
    Write-Host "✅ Upstream set to clean-deformation/$CURRENT_BRANCH" -ForegroundColor Green
} else {
    Write-Host "ℹ️  Keeping current upstream. You can push manually with:" -ForegroundColor Cyan
    Write-Host "   git push clean-deformation $CURRENT_BRANCH" -ForegroundColor White
}
Write-Host ""

# Summary
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "✅ PUSH COMPLETE" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Your cleaned code is now available at:" -ForegroundColor Green
Write-Host "🔗 https://github.com/milanbpatel90-a11y/clean-deformation" -ForegroundColor Cyan
Write-Host ""
Write-Host "Your remotes:" -ForegroundColor Yellow
git remote -v
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  • Visit the repository on GitHub" -ForegroundColor White
Write-Host "  • Update README with project status" -ForegroundColor White
Write-Host "  • Share with team members" -ForegroundColor White
Write-Host ""
